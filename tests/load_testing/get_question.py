import json
import random

with open("questions.json") as file:
    questions = json.load(file)

def get_question() -> str:

    question = random.choice(questions)

    questions.remove(question)

    return question