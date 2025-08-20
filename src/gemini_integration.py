import os
import google.generativeai as genai
import re

def configure_gemini_api(api_key=None):
    """
    Configures the Google Gemini API with the provided API key.
    If no key is provided, it attempts to read from the GOOGLE_API_KEY environment variable.
    """
    if api_key is None:
        api_key = os.getenv("GOOGLE_API_KEY")

    if api_key:
        try:
            genai.configure(api_key=api_key)
            gemini_model = genai.GenerativeModel('gemini-2.0-flash')
            print("Gemini API configured successfully.")
            return gemini_model
        except Exception as e:
            print(f"Error configuring Gemini API: {e}")
            return None
    else:
        print("Gemini API key not found. Please set the GOOGLE_API_KEY environment variable or pass it directly.")
        return None

def get_title_and_polished_article_gemini(article_text, model):
    """
    Uses the Gemini model to generate a title and a polished version of a news article.
    """
    if model is None:
        return "Error: Gemini model not available.", "Error: Gemini model not available."

    prompt = f"""
    Given the following news article text:
    ---
    {article_text}
    ---

    Please perform the following tasks:
    1. Identify or formulate a concise and engaging headline for this article.
    2. Professionally rewrite this headline to be publication-ready.
    3. Professionally rewrite the main content of the article to be well-structured, clear, and engaging for a news website. Ensure the rewritten article is comprehensive and captures the essence of the original.

    Provide your response strictly in the following format, with no additional introductory or concluding text:
    TITLE: [Your professionally rewritten headline here]
    ARTICLE: [Your professionally rewritten article body here]
    """

    try:
        generation_config = genai.types.GenerationConfig(
            temperature=0.7,
            top_p=0.9,
        )
        response = model.generate_content(
            prompt,
            generation_config=generation_config,
        )

        content = response.text
        title_match = re.search(r"TITLE:\s*(.*?)\s*ARTICLE:", content, re.DOTALL | re.IGNORECASE)
        article_match = re.search(r"ARTICLE:\s*(.*)", content, re.DOTALL | re.IGNORECASE)

        extracted_title = title_match.group(1).strip() if title_match else "Error: Could not extract title."
        extracted_article = article_match.group(1).strip() if article_match else "Error: Could not extract article."

        # Fallback if the primary regex fails, try a simpler split
        if "Error: Could not extract title." in extracted_title or "Error: Could not extract article." in extracted_article:
            if "ARTICLE:" in content:
                parts = content.split("ARTICLE:", 1)
                title_part = parts[0]
                article_part = parts[1] if len(parts) > 1 else ""

                if "TITLE:" in title_part:
                    extracted_title = title_part.split("TITLE:", 1)[1].strip()
                extracted_article = article_part.strip()
            else:
                 extracted_title = "Error: Title not found in expected format."
                 extracted_article = content.strip()

        return extracted_title, extracted_article

    except Exception as e:
        print(f"Error during Gemini API call or parsing: {e}")
        return f"Error: API call failed - {str(e)}", f"Error: API call failed - {str(e)}"
