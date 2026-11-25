from locust import HttpUser, task, between 
import time
from get_question import get_question


class WebsiteUser(HttpUser):

    wait_time = between(1, 5)

    @task
    def query(self):
        self.client.post("/query", json={"prompt": get_question()})