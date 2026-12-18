"""
Finance Q&A RAG over Zerodha Varsity (personal experiment)

Crawls the Zerodha Varsity chapter sitemap, chunks and embeds every chapter
into a Chroma vector store, and answers investing questions with a
history-aware retrieval chain, served through a Gradio chat UI.

Originally written in Google Colab. Run locally with:
    pip install -r requirements.txt
    export OPENAI_API_KEY=...
    python finance_rag_colab.py
"""
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_community.document_loaders import WebBaseLoader
import bs4
from langchain_community.document_loaders import RecursiveUrlLoader

from urllib.request import Request, urlopen
from urllib.parse import urlparse
from bs4 import BeautifulSoup
import ssl

def get_sitemap(url):
    req = Request(
        url=url,
        headers={"User-Agent": "Mozilla/5.0"}
    )
    response = urlopen(req)
    xml = BeautifulSoup(
        response,
        "lxml-xml",
        from_encoding=response.info().get_param("charset")
    )
    return xml

def get_urls(xml, name=None, data=None, verbose=False):
    urls = []
    for url in xml.find_all("url"):
        if xml.find("loc"):
            loc = url.findNext("loc").text
            urls.append(loc)
    return urls

ssl._create_default_https_context = ssl._create_stdlib_context
url = "https://zerodha.com/varsity/chapter-sitemap2.xml"
xml = get_sitemap(url)
urls = get_urls(xml, verbose=False)

print(f"Found {len(urls)} Varsity chapter URLs")

import getpass
import os

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass()
    

docs = []
for i, url in enumerate(urls):
    loader = WebBaseLoader(url)
    docs.extend(loader.load())
    if i % 10 == 0:
        print("i", i)
        

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,
                                               chunk_overlap=200)
splits = text_splitter.split_documents(docs)
vectorstore = Chroma.from_documents(documents=splits,
                                    embedding=OpenAIEmbeddings())
retriever = vectorstore.as_retriever()


print("len(docs)", len(docs), "len(splits)", len(splits))
print("On average each document is split into", len(splits) / len(docs))

res = vectorstore.similarity_search("What are index funds?")

print(res)

# 2. Incorporate the retriever into a question-answering chain.
system_prompt = (
    "You are a financial assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer "
    "the question. If you don't know the answer, say that you "
    "don't know. Use three sentences maximum and keep the "
    "answer concise."
    "If the question is not clear ask follow up questions"
    "\n\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

llm = ChatOpenAI(model="gpt-4o-mini")

question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

response = rag_chain.invoke({"input": "What is index fund?"})
print("Response is\n------")
print(response["answer"])
# print(response["context"])

response = rag_chain.invoke({"input": "I want to give someone the right to manage my assists, what should I do?"})
print("Response is\n------")
print(response["answer"])
# print(response["context"])

from langchain.chains import create_history_aware_retriever
from langchain_core.prompts import MessagesPlaceholder

contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)

contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)
# If there is no chat_history, then the input is just passed directly to the
# retriever. If there is chat_history, then the prompt and LLM will be used to
# generate a search query. That search query is then passed to the retriever.

# This chain prepends a rephrasing of the input query to our retriever,
# so that the retrieval incorporates the context of the conversation.

history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

# history_aware_retriever and question_answer_chain in sequence, retaining
# intermediate outputs such as the retrieved context for convenience.
# It has input keys input and chat_history, and includes input, chat_history,
# context, and answer in its output.
rag_chain = create_retrieval_chain(history_aware_retriever,
                                   question_answer_chain)
from langchain_core.messages import AIMessage, HumanMessage

chat_history = []

question = "What is index fund?"
ai_msg_1 = rag_chain.invoke({"input": question, "chat_history": chat_history})
chat_history.extend(
    [
        HumanMessage(content=question),
        AIMessage(content=ai_msg_1["answer"]),
    ]
)

second_question = "What are examples of it?" # What are examples of index funds?
ai_msg_2 = rag_chain.invoke({"input": second_question, "chat_history": chat_history})

print(ai_msg_2["answer"])
# ── Gradio chat UI ─────────────────────────────────────────────
import gradio as gr

from langchain_core.messages import AIMessage, HumanMessage

def predict(question, chat_history):
  history_for_llm = []
  for turn in chat_history:
    if isinstance(turn, dict):  # Gradio "messages" format
      cls = HumanMessage if turn["role"] == "user" else AIMessage
      history_for_llm.append(cls(content=turn["content"]))
    else:  # older (user, assistant) tuple format
      history_for_llm.extend([HumanMessage(turn[0]), AIMessage(turn[1])])

  ai_msg = rag_chain.invoke({"input": question, "chat_history": history_for_llm})
  return ai_msg["answer"]

demo = gr.ChatInterface(predict,
    chatbot=gr.Chatbot(height=300),
    textbox=gr.Textbox(placeholder="Hi I am your virtual assistant, how can I help you today?", container=False, scale=7),
    title="DocumentQABot",
    theme="soft",
    examples=["What is an index fund?", "How do I read a balance sheet?", "What is an iron condor?"],
)
demo.launch(share=True, debug=True)            

