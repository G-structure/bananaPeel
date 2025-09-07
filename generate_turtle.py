import os
import io
from PIL import Image

def generate_turtle():
    """Generates an image of a turtle using the Gemini API."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY or GOOGLE_API_KEY not found in environment.")
        return

    try:
        import google_genai as genai

        client = genai.Client(api_key=api_key)
        print("Generating an image of a turtle...")
        res = client.images.generate(model='imagen-3.0-generate', prompt='a turtle')
        if hasattr(res, "images") and res.images:
            data = res.images[0].data
            img = Image.open(io.BytesIO(data))
            img.save("turtle.png")
            print("Image of a turtle saved to turtle.png")
        else:
            print("Failed to generate image.")

    except ImportError:
        print("The `google-genai` library is not installed. It is required for image generation.")
        print("I will try to install it.")
        os.system("pip install google-genai")
        generate_turtle()

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    generate_turtle()