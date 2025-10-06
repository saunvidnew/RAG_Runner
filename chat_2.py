

import os, asyncio, json, logging
from dotenv import load_dotenv
import itertools

import ollama, openai
import chromadb as cdb
from chromadb.utils import embedding_functions
from langchain_community.llms.openai import OpenAI


from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate import meteor

from accuracy_checker import Accuracy_Checker


logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
formatter = logging.Formatter(fmt="%(message)s", datefmt="%Y-%m-%d %H:%M:%S")
# f_handler = logging.FileHandler("logs.txt", "w", encoding="utf-8")
f_handler = logging.FileHandler("_chat_2.log", "w", encoding="utf-8")
s_handler = logging.StreamHandler()
f_handler.setFormatter(formatter)
s_handler.setFormatter(formatter)
logger.addHandler(f_handler)
logger.addHandler(s_handler)


import nltk, re, tiktoken
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)

# Define a custom tokenizer class
class NLTKWordTokenizer:
    def tokenize(self, text):
        return word_tokenize(text)
    
class TiktokenTokenizer:
    def tokenize(self, text: str):
        enc = tiktoken.encoding_for_model("gpt-4o")
        # encode returns list of ints; decode each back to string tokens
        tokens = enc.encode(text)
        return [enc.decode_single_token_bytes(tok).decode('utf-8', errors='ignore') for tok in tokens]

# nltk_custom_tokenizer = NLTKWordTokenizer()
nltk_custom_tokenizer = TiktokenTokenizer()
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


async def answerRetrievedFrom(content:list):
    sortedList = sorted(content, key=lambda x:x['page'])
    logger.info("Sources: ")
    for i in sortedList:
        logger.info(i)
    return

#  metrics calculation
async def clean_text(text):
    """Lowercase and remove punctuation."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    # text = word_tokenize(text)
    return text

async def calculate_bleu(reference, candidate):


    reference = [word_tokenize(r) for r in reference]
    # reference = word_tokenize(reference)
    candidate = word_tokenize(candidate)

    score = sentence_bleu(
                        reference, 
                        candidate, 
                        weights=(0.9, 0.1, 0, 0),
                        # smoothing_function=smoothie
                    )
    return score

def preprocess_for_rouge(text):
    # Only basic cleaning - keep original wording
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text  # No tokenization, lemmatization, or stopword removal

async def calculate_rouge(reference_text, candidate_text):

    reference_text = [preprocess_for_rouge(r) for r in reference_text]
    candidate_text = preprocess_for_rouge(candidate_text)

    scorer = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'], 
        # use_stemmer=True, 
        # split_summaries=True,
        # tokenizer=nltk_custom_tokenizer
    )
    r_score = scorer.score_multi(reference_text, candidate_text)
    return r_score['rouge1'].fmeasure, r_score['rouge2'].fmeasure, r_score['rougeL'].fmeasure  


async def calculate_meteor(reference, candidate):
    reference = [r[0].split(" ") for r in reference]
    candidate = candidate.split(" ")
    return meteor(reference, candidate)

async def generateMetrics(reference, candidate):
    try:
        
        bleu_score = await calculate_bleu(reference, candidate)
        logger.info(f"BLEU:\t{bleu_score}")

        r1, r2, rL = await calculate_rouge(reference, candidate)
        logger.info(f"Rouge1:\t{r1}")
        logger.info(f"Rouge2:\t{r2}")
        logger.info(f"RougeL:\t{rL}")

        return bleu_score, r1

    except Exception as e:
        logger.error(f"Error calculating metrics: {e}")



async def main():

    load_dotenv(dotenv_path=".env", verbose=True, override=True)
    chroma_db_name = os.environ.get('CHROMA_DB')
    chroma_db_collection_name = os.environ.get('CHROMA_DB_COLLECTION_NAME')
    data_folder = os.environ.get('DATA_FOLDER')

    model_names = os.environ.get('MODEL_NAMES').split(",")
    # model_names = ['gpt-4o']
    comparison = os.environ.get('COMPARISON')

    logger.info(f"Chroma DB: {chroma_db_name}")
    logger.info(f"Chroma DB Collection: {chroma_db_collection_name}")
    logger.info(f"Data Folder: {data_folder}")
    logger.info(f"Model Names: {model_names}")


    embedding_function = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.environ.get("OPENAI_API_KEY"),
        model_name="text-embedding-3-large"
    )

    db_name = chroma_db_name
    db_client = cdb.PersistentClient(db_name)
    db_collection = db_client.get_or_create_collection(chroma_db_collection_name, embedding_function=embedding_function)

    accuracy_checker = Accuracy_Checker()


    if int(comparison):
        user_question = input("Please enter your question: ")
        results = db_collection.query(
            query_texts=[user_question],
            n_results=5
        )
        prompt = f"""You are a helpful assistant. You are helping a user understand a complex document. The user asks you a question about the document. You don't use your internal knowledge and don't make things up. If you don't know the answer just say 'I don't know'. But you only answer questions based on the information present in the document and the context i'm providing you. 
        -----------------------------------
        context = {results['documents'][0]}
        """
        response = ollama.chat(
            model=model_names[0],
            messages=[
                {
                    "role": "system",
                    "content": prompt
                },
                {
                    "role": "user", 
                    "content": f"{user_question}"
                }
            ],
            # format="json"
            # options={"temperature": 0.5}
        )
        response_text = response.message.content
        await generateMetrics(results['documents'][0], response_text)

    else:

        openai_api_key = os.environ.get('OPENAI_API_KEY')
        deepseek_api_key = os.environ.get('DEEPSEEK_API_KEY')
        deepseek_url = os.environ.get('DEEPSEEK_URL')
        openai_client = openai.OpenAI(
            api_key=openai_api_key
        )
        deepseek_client = openai.OpenAI(
            api_key=deepseek_api_key,
            base_url=deepseek_url
        )

    
        with open("compare_final_test_1.json", "r", encoding='utf-8') as f:
            questions = json.load(f)

        for model in model_names:

            all_accuracy = []
            logger.info(f"\nMODEL: {model}")

            for section, q in questions.items():
                # logger.info(f"{section} {q}")

                for qn in questions[section]['questions']:

                    user_question = qn['question']
                    results = db_collection.query(
                        query_texts=[user_question],
                        n_results=10
                    )
                    
                    # prompt = f"""You are an extractive summarization assistant. Answer the question using ONLY the exact words and phrases from the provided context. Do not paraphrase, rephrase, or use synonyms. Copy sentences directly from the context when they answer the question.

                    # If multiple references contain the answer, combine exact phrases from all relevant sections. Maintain the original wording and terminology from the context. Answer using direct quotes and exact wording from the context.

                    # #### Context:
                    # {''.join(results['documents'][0])}
                    # """

                    prompt = f"""You are a helpful assistant. You are helping a user understand a complex document. The user asks you a question about the document, You don't use your internal knowledge and don't make things up. Only answer questions based on the information present in the document and the context i'm providing you. If you don't know the answer just say 'I cannot find any information regarding this.' and answer anything related to the question that you can find from the document.
                    
                    # #### Context:
                    # {''.join(results['documents'][0])}
                    """
                    
                    

                    if model == 'gpt-4o':
                        response = openai_client.chat.completions.create(
                            model=model,
                            messages=[
                                {
                                    "role": "system",
                                    "content": prompt
                                },
                                {
                                    "role": "user", 
                                    "content": f"{user_question}"
                                }
                            ]
                        )
                        response_text = response.choices[0].message.content

                        await asyncio.sleep(1)
                    
                    elif model == 'deepseek-chat':
                        response = deepseek_client.chat.completions.create(
                            model=model,
                            messages=[
                                {
                                    "role": "system",
                                    "content": prompt
                                },
                                {
                                    "role": "user", 
                                    "content": f"{user_question}"
                                }
                            ]
                        )
                        response_text = response.choices[0].message.content

                        await asyncio.sleep(1)

                    else:
                        response = ollama.chat(
                            model=model,
                            messages=[
                                {
                                    "role": "system",
                                    "content": prompt
                                },
                                {
                                    "role": "user", 
                                    "content": f"{user_question}"
                                }
                            ],
                        )
                        response_text = response.message.content

                        await asyncio.sleep(1)

                    reference_text = qn['references']

                    logger.info(f"\nQuestion: {user_question}")
                    logger.info(f"Answer: {response_text}")
                    bleu, r1 = await generateMetrics(reference_text, response_text)
                    acc = await accuracy_checker.check_accuracy(reference_text, ''.join(results['documents'][0]), response_text, bleu, r1)
                    # # logger.info(f"\n{user_question}\n{reference_text}\n{response_text}\n")
                    
                    all_accuracy.append(acc)


                    
                    # logger.info(f"\n")

            for index, each_acc in enumerate(all_accuracy):
                logger.info(f"Question: {index+1}\n{each_acc}\n")
            
            logger.info(f"\n")
    return



if __name__ == '__main__':
    asyncio.run(main()) 