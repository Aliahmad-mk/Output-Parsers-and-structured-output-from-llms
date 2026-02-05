from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser , JsonOutputParser
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from langchain_mistralai import ChatMistralAI
from typing import TypedDict

key = "Your Api here"

model = ChatMistralAI(
    model="mistral-large-latest",
    mistral_api_key= key,  # Direct key,
    temperature=0.7
)


schema = [
    ResponseSchema(name = "fact1", description = "Fact 1 about the topic" ),
    ResponseSchema(name = "fact2", description = "Fact 2 about the topic" ),
    ResponseSchema(name = "fact3", description = "Fact 3 about the topic" ),
    ResponseSchema(name = "fact4", description = "Fact 4 about the topic" ),
    ResponseSchema(name = "fact5", description = "Fact 5 about the topic" )
]


parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template= "Give me 5 facts of the topic -> {topic} \n {format_instruction}.",
    partial_variables={"format_instruction": parser.get_format_instructions()},
    input_variables= ["topic"]
)

chain = template | model | parser
result = chain.invoke({"topic": "Blockchain with Ai"})
print(result)

print("-"*100)
print(type(result))

#We cannot validate data in this parser