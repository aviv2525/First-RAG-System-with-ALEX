from google import genai

# This will use the GOOGLE_API_KEY environment variable for authentication
client = genai.Client(api_key="AIzaSyCvO5IwSBL_ZoN9Cw-QfBRGv3aLLPACcuo")

response = client.models.generate_content(
    model="gemini-3-flash-preview",
    contents="what is the capital of France?",
)

print(response.text)
