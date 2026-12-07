from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

os.environ['LANGSMITH_PROJECT'] = 'Sequential LLM App'

load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

model = ChatGoogleGenerativeAI(model="gemini-3.6-flash")

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

config ={
    'run_name': 'Sequential Run',
    'tags': ['llm apps', 'summarization', 'report-generation' ],
    'metadata': {'model':'gemini 3.6 flash', 'parser': 'StrOutputParser'}
}

result = chain.invoke({'topic': 'Unemployment in India'}, config= config)

print(result)
