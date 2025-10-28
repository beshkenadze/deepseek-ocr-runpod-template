"""
Local testing script for DeepSeek-OCR on RTX4090
Run this to test the model locally before deploying to RunPod
"""

import os
import base64
from PIL import Image
from io import BytesIO
from vllm import LLM, SamplingParams
from vllm.model_executor.models.deepseek_ocr import NGramPerReqLogitsProcessor

# Configuration for RTX4090
MODEL_NAME = "deepseek-ai/DeepSeek-OCR"
GPU_MEMORY_UTILIZATION = 0.90  # Adjust if OOM (try 0.85 or 0.80)
MAX_MODEL_LEN = 8192

print("Initializing DeepSeek-OCR on RTX4090...")
print(f"Model: {MODEL_NAME}")
print(f"GPU Memory Utilization: {GPU_MEMORY_UTILIZATION}")

# Initialize vLLM with DeepSeek-OCR specific configuration
llm = LLM(
    model=MODEL_NAME,
    tensor_parallel_size=1,  # Single GPU
    gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
    max_model_len=MAX_MODEL_LEN,
    dtype="auto",  # Will use float16 or bfloat16 automatically
    # DeepSeek-OCR specific settings
    enable_prefix_caching=False,
    mm_processor_cache_gb=0,
    logits_processors=[NGramPerReqLogitsProcessor],
    limit_mm_per_prompt={"image": 10},
)
print("✅ Model loaded successfully!\n")


def test_ocr(image_path: str, prompt: str = "Free OCR."):
    """
    Test OCR on a local image

    Args:
        image_path: Path to image file
        prompt: OCR prompt (default: "Free OCR.")
    """
    print(f"Processing image: {image_path}")
    print(f"Prompt: {prompt}\n")

    # Load image
    image = Image.open(image_path).convert("RGB")

    # Prepare prompt with <image> token
    if "<image>" not in prompt:
        full_prompt = f"<image>\n{prompt}"
    else:
        full_prompt = prompt

    # Prepare input
    model_input = {
        "prompt": full_prompt,
        "multi_modal_data": {"image": image}
    }

    # Sampling parameters
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=8192,
    )

    # Generate
    print("🔄 Running inference...")
    outputs = llm.generate([model_input], sampling_params)

    # Extract result
    result_text = outputs[0].outputs[0].text

    print("\n" + "="*80)
    print("📄 OCR RESULT:")
    print("="*80)
    print(result_text)
    print("="*80 + "\n")

    return result_text


def test_with_base64(image_path: str):
    """
    Test with base64 encoded image (simulates API usage)
    """
    print(f"Testing with base64 encoding: {image_path}\n")

    # Read and encode image
    with open(image_path, "rb") as f:
        image_data = f.read()

    base64_string = base64.b64encode(image_data).decode("utf-8")
    print(f"Base64 length: {len(base64_string)} characters")

    # Decode back
    image_bytes = base64.b64decode(base64_string)
    image = Image.open(BytesIO(image_bytes)).convert("RGB")

    # Test OCR
    return test_ocr_with_image(image, "Free OCR.")


def test_ocr_with_image(image: Image.Image, prompt: str):
    """Test with PIL Image object"""
    full_prompt = f"<image>\n{prompt}"

    model_input = {
        "prompt": full_prompt,
        "multi_modal_data": {"image": image}
    }

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=8192,
    )

    print("🔄 Running inference...")
    outputs = llm.generate([model_input], sampling_params)
    result_text = outputs[0].outputs[0].text

    print("\n" + "="*80)
    print("📄 OCR RESULT:")
    print("="*80)
    print(result_text)
    print("="*80 + "\n")

    return result_text


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python test_local.py <image_path> [prompt]")
        print("\nExamples:")
        print('  python test_local.py page_1.jpg')
        print('  python test_local.py invoice.png "Extract all text"')
        print('  python test_local.py document.jpg "<image>\\n<|grounding|>Convert to markdown."')
        sys.exit(1)

    image_path = sys.argv[1]
    prompt = sys.argv[2] if len(sys.argv) > 2 else "Free OCR."

    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found: {image_path}")
        sys.exit(1)

    # Run test
    result = test_ocr(image_path, prompt)

    print("\n✅ Test completed successfully!")
