import gradio as gr
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load your pre-trained model (adjust path to your model)
model = load_model('final2.h5')

# Define a function to preprocess the image
def preprocess_image(img):
    print(img)
    # Resize the input image to the size expected by your model (example: 224x224 for many models)
    img = img.resize((240, 240))
    
    # Convert the image to a numpy array and normalize the pixel values to [0, 1]
    img_array = np.array(img) / 255.0
    
    # Add a batch dimension (since the model expects input in the shape (batch_size, height, width, channels))
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array



# Define the function that will be used by Gradio
def deepfake_detection(image):
    try:
        # Preprocess the image
        preprocessed_image = preprocess_image(image)
        
        # Make the prediction with the loaded model
        prediction = model.predict(preprocessed_image)
        
        # Assuming the model returns a probability for 'Fake' at index 1 and 'Real' at index 0
        print(prediction)
        if prediction[0][0] > 0.5:
            return "Real"
        else:
            return "Fake"
    except Exception as e:
        return f"Error: {e}"

# Create a Gradio interface
interface = gr.Interface(
    fn=deepfake_detection,  # Function to run the model
    inputs=gr.Image(type="pil"),  # Input is an image (PIL format)
    outputs="text",  # Output is text (prediction result)
    title="AI Deepfake Detection",  # Title of the Gradio interface
    description="Upload an image to check if it's a deepfake using AI detection.",  # Description
    examples=[["data/real_and_fake_face/training_fake/easy_15_0011.jpg"], ["data/real_and_fake_face/training_real/real_00001.jpg"]],
)

# Launch the Gradio app
interface.launch(debug=True)