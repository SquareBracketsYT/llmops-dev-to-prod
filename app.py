import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pathlib import Path
from langfuse import get_client

from rag import create_vector_store, get_context

# Load environment variables from .env file
load_dotenv()

GEMINI_API = os.getenv("GEMINI_API")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

st.set_page_config(
    page_title="Support Copilot",
    page_icon=":robot_face:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Shopping Support Copilot")
st.caption("This is AI-powered support copilot for shopping. It can help you with product recommendations, order tracking, and more.")

# Validate that the GEMINI_API key is set
if not GEMINI_API:
    st.error("GEMINI_API key is not set. Please set it in the .env file.")
    st.stop()

# Create a Gemini client
client = genai.Client(api_key=GEMINI_API)
langfuse= get_client()

# Load Prompt Template
# prompt_path = Path("prompts/support_prompt_v1.txt")
# prompt_template = prompt_path.read_text(
#     encoding="utf-8"
# )

# Load Prompt from Langfuse
support_prompt = langfuse.get_prompt(
    "sqb-smart-shopping-assistant",
    label="production"
)

# Create vector store once per streamlit session
@st.cache_resource
def load_knowledge_base():
    return create_vector_store()

vector_store = load_knowledge_base()

# Create a text input for user queries
user_query = st.text_input(
    "Ask me anything about shopping support:", 
    placeholder="e.g., Can you recommend a good laptop for gaming?")

# Generate a response when the user submits a query
if st.button("Generate Answer"):
    if user_query:
        try:
            with langfuse.start_as_current_observation(
                as_type="span",
                name="support_request",
                input={"question": user_query}
            ) as request_span:

                # 1. Retrieve relevant policy documents
                with langfuse.start_as_current_observation(
                    as_type="retriever",
                    name="policy_retriever",
                    input={"question":user_query}
                ) as retrieval_span:
                    
                    with st.spinner("Searching knowledge base..."):
                        context, sources = get_context(vector_store, user_query)
                        retrieval_span.update(
                            output={
                                "sources": sources,
                                "context": context
                            }
                        )
                # print("Context:",context)
                # print("Sources:",sources)

                # 2. Build Prompt
                # prompt = prompt_template.format(
                #     context=context,
                #     question=user_query
                # )

                prompt = support_prompt.compile(
                    context=context,
                    question=user_query
                )

                # 3. Generate answer using Gemini
                with langfuse.start_as_current_observation(
                    as_type="generation",
                    name="gemini-ans-generation",
                    model=GEMINI_MODEL,
                    input={"question":user_query}
                ) as generation:

                    with st.spinner("Generating response..."):
                        print("Prompt to Gemini:", prompt)
                        response = client.models.generate_content(
                            model=GEMINI_MODEL,
                            contents=prompt
                        )

                        answer = response.text or ""
                        # Capture token usage when returned by Gemini
                        usage_metadata = getattr(
                            response, "usage_metadata", None
                        )

                        usage = {}

                        if usage_metadata:
                            input_tokens = getattr(
                                usage_metadata, "prompt_token_count"
                            )
                            output_tokens = getattr(
                                usage_metadata, "candidates_token_count"
                            )
                            total_tokens = getattr(
                                usage_metadata, "total_token_count", None
                            )

                            if input_tokens is not None:
                                usage["input_tokens"] = input_tokens

                            if output_tokens is not None:
                                usage["output_tokens"] = output_tokens

                            if total_tokens is not None:
                                usage["total_tokens"] = total_tokens

                        generation.update(
                            output={
                                "answer": answer,
                                "retrieved_sources": sources
                            }
                        )

                st.subheader("Response:")
                st.write(response.text)
                st.subheader("Retrieved sources")
                for source in sources:
                    st.write(f"- {source}")

                if usage:
                    st.caption(
                        f"Tokens - Input: {usage.get('input_tokens', 'N/A')} | "
                        f"Output: {usage.get('output_tokens', 'N/A')} | "
                        f"Total: {usage.get('total_tokens', 'N/A')} | "
                    )

        except Exception as e:
            st.error(f"An error occurred while generating the response: {e}")
    else:
        st.warning("Please enter a query before generating an answer.")