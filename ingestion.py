import os
import sys
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_unstructured import UnstructuredLoader
from langchain_openai import OpenAIEmbeddings

from dotenv import load_dotenv


# Git for Windows puts an MSYS libmagic DLL on PATH. python-magic loads it
# into CPython and the process dies with an access violation, so drop those
# directories before unstructured imports magic. Detection then uses the
# filename extension, which is enough for .txt and .pdf.
if sys.platform == "win32":
    os.environ["PATH"] = os.pathsep.join(
        entry
        for entry in os.environ.get("PATH", "").split(os.pathsep)
        if not (
            entry and os.path.exists(os.path.join(entry, "msys-magic-1.dll"))
        )
    )


load_dotenv(".env.project") # load addtional vars
load_dotenv(override=True)

persist_directory = "./.chroma"

if os.path.isdir(persist_directory):
    vectorstore = Chroma(
        collection_name="rag-chroma",
        persist_directory=persist_directory,
        embedding_function=OpenAIEmbeddings(),
    )
else:
    urls = [
        "https://lilianweng.github.io/posts/2023-06-23-agent/",
        "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
        "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
    ]

    print('Getting documents from the web')

    docs = [
        UnstructuredLoader(
            web_url=url, chunking_strategy="basic", max_characters=1000000
        ).load()
        for url in urls
    ]
    docs_list = [item for sublist in docs for item in sublist]

    print(docs_list)

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=250, chunk_overlap=0
    )

    print('Chunking documents')

    doc_splits = text_splitter.split_documents(docs_list)

    print('Getting documents in ChromaDB')

    vectorstore = Chroma.from_documents(
        documents=doc_splits,
        collection_name="rag-chroma",
        embedding=OpenAIEmbeddings(),
        persist_directory=persist_directory,
    )

    print('Done')


retriever = vectorstore.as_retriever()

