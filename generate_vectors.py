import os, asyncio, json, logging
from dotenv import load_dotenv

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.llms.openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFDirectoryLoader
import chromadb as cdb
from chromadb.utils import embedding_functions

from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai.embeddings import OpenAIEmbeddings
# ...other imports as before...

load_dotenv()

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
formatter = logging.Formatter(fmt="%(message)s", datefmt="%Y-%m-%d %H:%M:%S")
f_handler = logging.FileHandler("_chunking.log", "w", encoding="utf-8")
# f_handler = logging.FileHandler("logs.txt", "w", encoding="utf-8")
s_handler = logging.StreamHandler()
f_handler.setFormatter(formatter)
s_handler.setFormatter(formatter)
logger.addHandler(f_handler)
logger.addHandler(s_handler)





import nltk, re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

async def preprocess_text(text):
    if isinstance(text, list):
        text = " ".join(text)
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

def preprocess_list_of_texts(texts):
    return [preprocess_text(text) for text in texts]



async def main():
    # logger.info("TESTING...")

    
    chroma_db_name = os.environ.get('CHROMA_DB')
    chroma_db_collection_name = os.environ.get('CHROMA_DB_COLLECTION_NAME')
    data_folder = os.environ.get('DATA_FOLDER')
    model_names = os.environ.get('MODEL_NAMES').split(",")

    logger.info(f"Chroma DB: {chroma_db_name}")
    logger.info(f"Chroma DB Collection: {chroma_db_collection_name}")
    logger.info(f"Data Folder: {data_folder}")
    logger.info(f"Model Names: {model_names}")

    # ----- RUN ONLY ONCE -----
    # Read all PDF files from the test_docs folder
    pdf_folder = data_folder
    loader = PyPDFDirectoryLoader(pdf_folder)
    raw_documents = loader.load()
    
    chunk_embedding_function = OpenAIEmbeddings(openai_api_key=os.environ.get("OPENAI_API_KEY"))

    #  Set up vector database in chromaDB
    chroma_embedding_function = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.environ.get("OPENAI_API_KEY"),
        # model_name="text-embedding-ada-002"
        model_name="text-embedding-3-large"
    )

    text_splitter = SemanticChunker(
        chunk_embedding_function,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=95.0,
        min_chunk_size=5
    )
    # logger.info(embedding_function)
    logger.info(text_splitter)

    #  database
    db_name = chroma_db_name
    db_client = cdb.PersistentClient(db_name)
    db_collection = db_client.get_or_create_collection(chroma_db_collection_name, embedding_function=chroma_embedding_function)

    #  Insert text into the database ---------
    chunks = text_splitter.split_documents(raw_documents)
    for idx, chunk in enumerate(chunks):
        # db_collection.upsert(
        #                 ids=str(idx),
        #                 metadatas=chunk.metadata,
        #                 documents=chunk.page_content)
        # logger.info(f"Inserted chunk {idx} into collection")

        doc = chunk.page_content
        if not doc or not isinstance(doc, str) or doc.strip() == "":
            logger.warning(f"Skipping chunk {idx} — empty or invalid content")
            continue

        db_collection.upsert(
            ids=[str(idx)],
            metadatas=[chunk.metadata],
            documents=[doc]
        )
        logger.info(f"Inserted chunk {idx} into collection")
    # # ----- END RUN ONLY ONCE -----

    return

if __name__ == '__main__':
    asyncio.run(main()) 