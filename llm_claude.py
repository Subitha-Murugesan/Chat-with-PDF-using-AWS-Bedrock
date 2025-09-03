import boto3
import json

import boto3
import json

prompt="""
    <s>[INST]Human: Act as a Shakespeare and write a poem on Genertaive AI
    Assistant:[/INST]
"""

bedrock=boto3.client(service_name="bedrock-runtime")

payload ={
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 200,
    "top_k": 250,
    "stop_sequences": [],
    "temperature": 1,
    "top_p": 0.999,
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": prompt
          }
        ]
      }
    ]
  }

model_id = "eu.anthropic.claude-sonnet-4-20250514-v1:0"
response=bedrock.invoke_model(body=json.dumps(payload), modelId="eu.anthropic.claude-sonnet-4-20250514-v1:0")
response_content=response.get("body").read()
response_data=json.loads(response_content)
print(response_data)
print(response_data["content"][0]["text"])