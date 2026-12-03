"""This module aims to analyze the sentiment of an input text"""

import json
import requests

def sentiment_analyzer(text_to_analyse):
    """This function takes the text and passes it to Watson for sentiment analysis"""
    url = 'https://sn-watson-sentiment-bert.labs.skills.network/v1/watson.runtime.nlp.v1/' + \
    'NlpService/SentimentPredict'
    header = {"grpc-metadata-mm-model-id": "sentiment_aggregated-bert-workflow_lang_multi_stock"}
    myobj = { "raw_document": { "text": text_to_analyse } }
    response = requests.post(url, json = myobj, headers=header, timeout=5000)
    if response.status_code == 500:
        return {"label":None, "score":None}

    jsonresponse = json.loads(response.text)
    label = jsonresponse["documentSentiment"]["label"]
    score = jsonresponse["documentSentiment"]["score"]
    return {"label":label, "score":score}
