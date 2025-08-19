from langchain.llms import HuggingFaceHub
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.document_loaders.csv_loader import CSVLoader
import os
from langchain.prompts import PromptTemplate
import streamlit as st 

os.environ['HUGGINGFACEHUB_API_TOKEN'] = 'you_key'
llm = HuggingFaceHub(repo_id="google/flan-t5-large")

loader = CSVLoader(file_path=r"/content/upmyranks_chatbot_prompts_responses.csv",source_column='Prompt',encoding='latin-1')
data = loader.load()

embedding = HuggingFaceEmbeddings()

vectorbd = FAISS.load_local('/content/faiss_index',embedding,allow_dangerous_deserialization=True)
retriever = vectorbd.as_retriever(search_type="similarity")

Prompt = """Given the following context, provide a detailed, clear, and informative response to the question. 
Expand the answer by rephrasing, adding details, or elaborating, but keep the response relevant.
In the answer, try to provide as much text as possible from the "Response" section in the source document context without making much changes. 

**CONTEXT**: {context}

**QUESTION**: {question}"""


PROMPT = PromptTemplate(template=Prompt, input_variables=['context','question'])
chain_type_kwargs = {'prompt': PROMPT}

QA = RetrievalQA.from_chain_type(llm=llm ,
                                 chain_type='stuff', 
                                 retriever=retriever, 
                                 input_key='query',
                                 return_source_documents=True,
                                 
                                 )

if 'history' not in st.session_state :
  st.session_state['history'] = []

  st.session_state                                   
st.title("QA Bot")

query = st.text_input("Ask Your Doubts!:")

if st.button("Get Answer"):
    if query:
        result = QA({"query": query})
        st.text_area("Answer:", value=result['result'])

        st.session_state['history'].append((query,result['result']))

    else:
        st.write("Please enter a question.")

st.write('Recent')
for q,a in reversed(st.session_state['history']):
          st.write(f'**QUESTION** - {q}')
          st.write(f'**ANSWER** - {a}')
          st.write('----------------------------------------------------')





