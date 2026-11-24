import json
import random

with open("tests/load_testing/questions.json") as file:
    questions = json.load(file)

def get_question() -> str:

    question = random.choice(questions)

    #optionally remove the question from the list to avoid repetition
    #questions.remove(question)

    return question