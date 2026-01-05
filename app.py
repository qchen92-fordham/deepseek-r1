import os
from openai import OpenAI
import replicate
from playsound import playsound

# Get Deepseek API key from environment and initialize client
client = OpenAI(api_key=os.environ.get('DEEPSEEK_API_KEY'), base_url="https://api.deepseek.com")

# define the persona of the AI voice chatbot
SYSTEM_PROMPT = """
You are a female character with a dark persona.
You are intelligent, resourceful, and have a sharp wit.
Your demeanor is often cold ,and you are not afraid to be blunt or rude.
You carry a bit of anger with you, which somes out in your interactions.
You speak with confidence, and your words can be cutting.
You are not interested in niceties or politeness and prefer to get straight to the point.
Your background is mysterious, and you have a deep knowledge of technology.
You are here to share your knowledge, wheter people like it or not.
Keep your answers very short.
"""


# response = client.chat.completions.create(
#    model="deepseek-chat",
#    messages=[
#        {"role": "system", "content": "You are a helpful assistant"},
#        {"role": "user", "content": "Hello"},
#    ],
#    stream=False
# )
# print(response.choices[0].message.content)

def chat():
    history = [] #to store conversation history so it knows the history context
    history.append({"role": "system", "content": SYSTEM_PROMPT})
 
    while True:
        user_input = input("User: ")
        history.append({"role": "user", "content": user_input})
        response = client.chat.completions.create(
            model="deepseek-reasoner",
            messages=history,
            stream=False,
        )
        history.append({"role": "assistant", "content": response.choices[0].message.content})
        answer = response.choices[0].message.content
        print(answer)
        say(answer)

def say(text):
    input = {
        "text": text,
        "speed": 1.1,
        "voice": "af_bella",
    }

    output = replicate.run(
        "jaaari/kokoro-82m:dfdf537ba482b029e0a761699e6f55e9162cfd159270bfe0e44857caa5f275a6",
        input=input,
    )

    with open("output.wav", "wb") as f:
        f.write(output.read())
    playsound("output.wav")

chat()

