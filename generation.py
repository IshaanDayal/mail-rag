"""
Generation module for producing answers using LLM.

This module handles prompt construction and LLM interaction
to generate answers grounded in retrieved context using Google's Gemini API.
"""

from typing import Optional, List
from config import get_gemini_api_key


def get_available_models(api_key: str) -> List[str]:
    """
    Get list of available Gemini models from the API.
    
    Args:
        api_key: Gemini API key
        
    Returns:
        List of available model names
    """
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        models = genai.list_models()
        return [model.name.split('/')[-1] for model in models if 'generateContent' in model.supported_generation_methods]
    except Exception:
        # If we can't list models, return common model names
        return ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro", "gemini-pro"]


def find_best_model(api_key: str, preferred_models: List[str] = None) -> str:
    """
    Find the best available Gemini model, trying latest versions first.
    
    Args:
        api_key: Gemini API key
        preferred_models: List of model names to try in order (default: latest first)
        
    Returns:
        Name of the best available model
    """
    if preferred_models is None:
        preferred_models = [
            "gemini-2.5-pro",    # Latest and fastest
            "gemini-2.0-flash",    # Newer version
            "gemini-1.5-flash",    # Stable and fast
            "gemini-1.5-pro",      # Higher quality
            "gemini-pro"           # Fallback
        ]
    
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        
        # Try each preferred model in order
        for model_name in preferred_models:
            try:
                model = genai.GenerativeModel(model_name)
                # If we can create the model object, it's available
                return model_name
            except Exception:
                continue
        
        # If none work, try to list available models
        available = get_available_models(api_key)
        if available:
            # Prefer flash models for speed
            for model in available:
                if "flash" in model.lower():
                    return model
            return available[0]
        
        # Last resort fallback
        return "gemini-1.5-flash"
    except Exception:
        return "gemini-1.5-flash"


class AnswerGenerator:
    """Generator for creating answers from retrieved context using Gemini."""
    
    def __init__(self, model_name: Optional[str] = None, api_key: Optional[str] = None, auto_detect: bool = True):
        """
        Initialize the answer generator.
        
        Args:
            model_name: Gemini model name to use. If None and auto_detect=True, 
                       automatically finds the best available model (default: None)
                       Valid names: "gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash",
                                   "gemini-1.5-pro", "gemini-pro"
            api_key: Gemini API key (if None, tries to load from config/env)
            auto_detect: If True and model_name is None, automatically detect best model (default: True)
        """
        # Load API key from various sources
        if api_key:
            self.api_key = api_key
        else:
            try:
                #insert key here
                self.api_key = ''
            except ValueError as e:
                raise ValueError(str(e))
        
        # Import and initialize Gemini client
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
        except ImportError:
            raise ImportError(
                "google-generativeai package required. Install with:\n"
                "  pip install google-generativeai"
            )
        
        # Determine which model to use
        self.model_name = "gemini-2.5-flash"
        # if model_name is None and auto_detect:
        #     # Automatically find the best available model
        #     self.model_name = find_best_model(self.api_key)
        #     print(f"Using model: {self.model_name}")
        # elif model_name is None:
        #     # Use default
        #     self.model_name = "gemini-1.5-flash"
        # else:
        #     self.model_name = model_name
        
        # Initialize model with error handling and fallback
        try:
            self.model = genai.GenerativeModel(self.model_name)
        except Exception as e:
            # Model might not be available, try to find best alternative
            if auto_detect:
                print(f"Warning: Model '{self.model_name}' not available. Finding best alternative...")
                fallback_model = find_best_model(self.api_key, [self.model_name])
                if fallback_model != self.model_name:
                    print(f"Using fallback model: {fallback_model}")
                    self.model_name = fallback_model
                    self.model = genai.GenerativeModel(self.model_name)
                else:
                    raise ValueError(
                        f"Failed to initialize Gemini model '{self.model_name}': {str(e)}\n"
                        f"Please check that your API key is valid and has access to Gemini models."
                    )
            else:
                raise ValueError(
                    f"Failed to initialize Gemini model '{self.model_name}': {str(e)}\n"
                    f"Try setting auto_detect=True to automatically find an available model."
                )
    
    def _build_prompt(self, query: str, context: str) -> str:
        """
        Build the prompt for the LLM.
        
        Args:
            query: User query
            context: Retrieved context from chunks
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""You are a helpful assistant that answers questions based solely on the provided context from email documents.

IMPORTANT INSTRUCTIONS:
1. Answer the question using ONLY the information provided in the context below.
2. If the context does not contain enough information to answer the question, explicitly state: "I cannot answer this question based on the provided context."
3. Do not use any information outside of the provided context.
4. If you reference specific information, mention which email it came from (using the email_id and was sent to which person).
5. Be concise and accurate.

Context from emails:
{context}

Question: {query}

Return the answer for this query"""
        return prompt
    
    def generate(self, query: str, context: str, temperature: float = 0.0) -> str:
        """
        Generate an answer given a query and context.
        
        Args:
            query: User query
            context: Retrieved context from chunks
            temperature: Sampling temperature (0.0 for deterministic)
            
        Returns:
            Generated answer string
        """
        if not context.strip():
            return "I cannot answer this question because no relevant context was found in the email dataset."
        
        prompt = self._build_prompt(query, context)
        
        # write the prompt to a file
        with open("prompt.txt", "w") as f:
            f.write(prompt)
        
        try:
            # Use google.generativeai API (deprecated but stable)
            import google.generativeai as genai
            generation_config = genai.types.GenerationConfig(
                temperature=temperature,
                # max_output_tokens=500,
            )
            
            response = self.model.generate_content(
                prompt,
                generation_config=generation_config
            )
            
            # Extract text from response
            answer = response.text.strip()

            # write the answer to a file
            with open("answer.txt", "w") as f:
                f.write(answer)
            return answer
        
        except AttributeError:
            # Fallback: try accessing via candidates if direct text access fails
            try:
                if hasattr(response, 'candidates') and response.candidates:
                    answer = response.candidates[0].content.parts[0].text.strip()
                    return answer
            except:
                pass
            return "Error: Could not extract response from model."
        except Exception as e:
            return f"Error generating answer: {str(e)}"
