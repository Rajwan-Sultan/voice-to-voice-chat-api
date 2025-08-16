import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

class TextToLLM:
    def __init__(self):
        """
        Initialize the TextToLLM service with the provided API key.
        """
        load_dotenv()  # Ensure environment variables are loaded
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY not found in .env file")
        
        self.llm = ChatGroq(
            model="llama3-8b-8192",
            api_key=self.groq_api_key,
            max_tokens=1024,
            temperature=0.5,
        )
        self.output_parser = StrOutputParser()

    async def generate_response(self, prompt: str) -> str:
        """
        Generate a response from the LLM based on the provided prompt.
        """
        try:
            # Create a chat prompt template (updated for Jarvis-like behavior)
            chat_prompt = ChatPromptTemplate.from_messages([
                ("system", "You are Jarvis, an intelligent AI assistant created by Tony Stark. You are helpful, witty, and respond concisely. Summarize the given text if needed, or answer any questions asked."),
                ("user", "{prompt}")
            ])

            # Generate response using the LLM chain
            chain = chat_prompt | self.llm | self.output_parser
            response = await chain.ainvoke({"prompt": prompt})
            return response
        except Exception as e:
            raise ValueError(f"Error generating response: {str(e)}")