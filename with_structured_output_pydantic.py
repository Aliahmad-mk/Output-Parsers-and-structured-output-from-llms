from pydantic import BaseModel, Field , EmailStr
#It is not guaranteed that the data comes from LLM fullfill the pydantic requirement 
# so if name is not coming from the response sowe we have to make field optional   
from typing import Optional, Annotated , Literal
#Example of pydantic Model

class Student(BaseModel):
    name : str = Field(default = "Anonymous") #Setting default value 
    age : int = Field(gt = 0, lt = 120)
    CGPA : float = Field(gt = 0 , le = 4, description = "CGPA of the student")


data = {"age":20, "name" : "Ali Ahmad", "CGPA": 4.0}

#type coercing implicit type conversion convert string age into integer age it is mart enough

student1 = Student(**data)

print(student1)
print(student1.age)
print(student1.name)
print(type(student1))
print("-"*100)
from langchain_mistralai import ChatMistralAI

key = "Your Api here"

model = ChatMistralAI(
    model="mistral-large-latest",
    mistral_api_key= key,  # Direct key,
    temperature=0.7
)



# data name : datatype = Field
class Review(BaseModel):
    sentiment : Literal["positive","negative","neutral"] = Field(description= "Give the sentiment of the review it can be positive, negative and neutral")
    summary : str = Field(description= "Write the summary of the review")
    pros : Optional[list[str]] = Field(default= None,description = "Write the pros of the review") 
    cons : Optional[list[str]] =  Field(default = None, description = "Write the cons of the review")
    User_demand : Optional[str] =  Field(default = None, description= "Write the customer demand or need from the review")
    name : Optional[str] = Field(default = "Anonymous", description = "Write the name of the reviewr")
    Email : Optional[EmailStr] = Field(default= None, description= "Email of the customer")

structured_model = model.with_structured_output(Review)

prompt = """I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often. What really blew me away is the 200MP camera—the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x actually works well for distant objects, but anything beyond 30x loses quality.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung’s One UI still comes with bloatware—why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.

Pros:
Insanely powerful processor (great for gaming and productivity)
Stunning 200MP camera with incredible zoom capabilities
Long battery life with fast charging
S-Pen support is unique and useful
                                 
Review by Hania 
Email : hania@gmail.com
"""


response = structured_model.invoke(prompt)
print("It is a Pydantic Object")
print(response.name)

print(response)
print("-"*100)
print(type(response))
print()
print("-"*100)
 
#The response coming from model is not in dictionary and json format s we have to convert it into Dictionary and Json format to extract values from it 

print("It is a Pydantic Object that is converted into dictionary")
customer = response.model_dump()
print(customer)
print("-"*100)
print(customer["name"])
print("-"*100)
print(customer["pros"])
print("-"*100)
print(customer["cons"])
print("-"*100)
print(customer["sentiment"])
print("-"*100)
print(customer["User_demand"])
print("-"*100)
print(customer["Email"])
print("-"*100)
print(customer["summary"])
print("-"*100)

print(response.model_dump().keys())
print("-"*100)
print(response.model_dump_json)

#1.JSON schema hum tub use krta hain jub pora project aik language ma na bana rha hon multiple languages ma ban rha ho to hum us waqt json schema use krta hain 
#2. JSON aik universal data format hai jis ko har language smjh skta hai 