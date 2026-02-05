from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_mistralai import ChatMistralAI
from typing import TypedDict

key = "Your Api here"

model = ChatMistralAI(
    model="mistral-large-latest",
    mistral_api_key= key,  # Direct key,
    temperature=0.7
)

template = PromptTemplate(
    template= "Give me details of the topic -> {topic}.",
    input_variables= ["topic"]
)
template2 = PromptTemplate(
    template='Write summary on the topic. /n {topic}',
    input_variables=['topic']
)

prompt = template.invoke({
    "topic": "sun"
})

result = model.invoke(prompt)
print("-"*100)
print(result.content)
print("-"*100)
#The StrOutputParser is the simplest output parser in LangChain. It is used to parse the output
#of a Language Model (LLM) and return it as a plain string
parser = StrOutputParser()

chain1 = template | model | parser | template2 | model | parser
result1 = chain1.invoke({"topic": "Solidity Programming earning methods"})
print(result1)
print("-"*100)