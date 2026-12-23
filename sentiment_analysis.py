import dotenv
from transformers import pipeline
import os
from openai import OpenAI


dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        self.classifier = pipeline(
            "zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")

        self.messages = [
            {
                'role': 'system',
                'content': '''Classify the sentiment of the given text as positive, negative, or neutral.'''
            },
            {
                'role': 'user',
                'content': 'I absolutely love this product! It has exceeded my expectations.'
            },
            {
                'role': 'assistant',
                'content': 'Sentiment: Positive'
            },
            {
                'role': 'user',
                'content': 'It was an average experience. Nothing special.'
            },
            {
                'role': 'assistant',
                'content': 'Sentiment: Neutral'
            },
            {
                'role': 'user',
                'content': 'I am very disappointed with the service. It was terrible.'
            },
            {
                'role': 'assistant',
                'content': 'Sentiment: Negative'
            }
        ]

    def sentiment_analysis(self, text):
        # labels = ["positive", "negative", "neutral"]
        labels = ["finance", "health", "sports",
                  "politics", "entertainment", "technology"]
        result = self.classifier(text, candidate_labels=labels)
        return result


def main():
    analyzer = Analyzer()
    # sentiment = analyzer.sentiment_analysis("The movie is fantastic")
    sentiment = analyzer.sentiment_analysis(
        "fitness is important for a healthy lifestyle")
    print(f"Sentiment: {sentiment}")


if __name__ == "__main__":
    main()
