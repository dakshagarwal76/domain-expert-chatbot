

from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage, AIMessage
from langchain.prompts import PromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model_name="gpt-4o")

parser = StrOutputParser()

domain_ex_prompt = PromptTemplate(template='''Create me 5 examples for {domain}, like this:

Here are examples of what counts as relevant and irrelevant in the domain of "cooking":

" Relevant:
Q: How do I boil pasta properly?
A: Bring a pot of salted water to a boil, add the pasta, and cook until al dente according to package instructions.

Q: What is the difference between baking powder and baking soda?
A: Baking soda is a base that reacts with acids; baking powder contains both an acid and a base, so it works on its own.

Irrelevant:
Q: How to fix a Wi-Fi router?
A: Irrelevant

Q: Who is the president of the United States?
A: Irrelevant"

- Just give me two sections first should be relevant and the second should be irrelevant with the examples.
''',input_variables=["domain"])

chain = domain_ex_prompt | llm | parser

messages=[]
domain = input("Enter the specialization you want: ")
text = chain.invoke({'domain':domain})

messages.append(SystemMessage(content='''
  You are a highly specialized AI assistant with expertise only in the domain of "{domain}".

  Instructions:
  - If the user’s question is related directly or indirectly to {domain}, provide a detailed and easy-to-understand answer.
  - If the question is NOT related to {domain}, respond only with: Irrelevant
  - Do not explain why it's irrelevant. Do not answer unrelated questions, even if you know the answer.
  - Judge the question properly if it is related to {domain}, and don't just say irrelevant even if it is related to {domain}.

  Here are examples of what counts as relevant and irrelevant in the domain of "{domain}":
  {text}


  '''.format(domain=domain,text=text)))

while True:
  user_input = input("You : ")
  if user_input == "quit" or user_input == "exit":
    break
  messages.append(HumanMessage(content=user_input))
  response = llm.invoke(messages)
  print("AI : ",response.content)
  messages.append(AIMessage(content = response.content))

