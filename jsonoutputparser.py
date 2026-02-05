from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser , JsonOutputParser
from langchain_mistralai import ChatMistralAI
from typing import TypedDict

key = "4EAjca5nEbmKAibtGwCcRm7stdvt3nfk"

model = ChatMistralAI(
    model="mistral-large-latest",
    mistral_api_key= key,  # Direct key,
    temperature=0.7
)

parser = JsonOutputParser()


template = PromptTemplate(
    template= "Give me details of the topic -> {topic} \n {format_instruction}.",
    partial_variables={"format_instruction": parser.get_format_instructions()},
    input_variables= ["topic"]
)

chain = template | model | parser
result = chain.invoke({"topic":"Blockchain with Ai "})
print(result)

print("-"*100)
print(type(result))