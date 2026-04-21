import json
import re
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
from FlagEmbedding import FlagModel
import matplotlib.pyplot as plt
import os
import random
import torchvision.transforms as T
import logging
import uuid
from datetime import datetime

from vllm import LLM, SamplingParams
from qwen_vl_utils import smart_resize
import argparse
import time
# Import label dictionary
import sys
from runtime_config import append_required_sys_path, get_required_env

append_required_sys_path('MEME_LABEL_DICT_DIR')
from label_dict import label_dict, label_difference_dict, keywords_list
from Boxclipper import Boxclipper
from Textadder import load_image

# ================= 日志配置 =================
def setup_logging(log_dir="./logs"):
    """设置日志记录"""
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建唯一的日志文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    process_id = os.getpid()
    log_filename = f"inference_{timestamp}_pid{process_id}.log"
    log_path = os.path.join(log_dir, log_filename)
    
    # 配置日志格式
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(process)d - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8'),
            logging.StreamHandler()  # 同时输出到控制台
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"日志文件创建: {log_path}")
    return logger

# ================= Configuration =================
class Config:
    def __init__(self, model_path, test_jsonl_path, output_jsonl_path):
        self.MODEL_PATH = model_path
        self.TEST_JSONL_PATH = test_jsonl_path
        self.OUTPUT_JSONL_PATH = output_jsonl_path
        self.SIMILARITY_MODEL_PATH = get_required_env('MEME_SIMILARITY_MODEL_PATH')
        self.BASE_MODEL_PATH = get_required_env('MEME_BASE_MODEL_PATH')
        self.TRAIN_JSONL_PATH = get_required_env('MEME_TRAIN_JSONL_PATH')
        self.TEST_RANDOM_FILE = get_required_env('MEME_TEST_RANDOM_FILE')
        self.TRAIN_RANDOM_FILE = get_required_env('MEME_TRAIN_RANDOM_FILE')
        
        # 为每个进程创建唯一的输出目录
        self.process_id = os.getpid()
        self.session_id = str(uuid.uuid4())[:8]
        self.unique_output_dir = f"./generated_meme/process_{self.process_id}_{self.session_id}"
        
        # 设置日志
        self.logger = setup_logging()

# ================= Helper Functions =================
def extract_meme_text(text):
    # if no meme text, return the last ten words
    meme_section = re.search(r'Text on the Meme:\s*\n(.*)', text, re.DOTALL)
    if not meme_section:
        return text[-20:]
    
    cleaned_text = re.sub(
        r'^box\d+:\s*',
        '',
        meme_section.group(1).strip(),
        flags=re.MULTILINE
    )
    
    return cleaned_text.strip()

class SimilarityCalculator:
    def __init__(self, model_path):
        # Initialize on GPU 1 since it's smaller
        self.model = FlagModel(
            model_path,
            query_instruction_for_retrieval="为这个句子生成表示以用于检索相关文章：",
            use_fp16=True,
             #device="cuda:1"  # Explicitly use GPU 1
        )
    
    def calculate(self, text1, text2):
        if not text1.strip() or not text2.strip():
            return 0.0
        emb1 = self.model.encode(text1)
        emb2 = self.model.encode(text2)
        # Move tensors to the same device as the model
        return torch.nn.functional.cosine_similarity(
            torch.tensor(emb1).unsqueeze(0),
            torch.tensor(emb2).unsqueeze(0)
        ).item()

def replace_input_parameters(original_text, replacements=None):
    pattern = r"(Input Parameters.*?: \[\n)(.*?)(\n\])"
    match = re.search(pattern, original_text, re.DOTALL)
    
    if not match:
        return original_text
    
    prefix, params_block, suffix = match.groups()
    new_params = []
    
    for line in params_block.split('\n'):
        line = line.strip()
        if not line or line == ',':
            continue
        
        if ':' in line:
            key, value = line.split(':', 1)
            key = key.strip()
            value = value.strip().rstrip(',')

            if replacements is not None and key in replacements:
                new_value = replacements[key]
            elif key in label_difference_dict:
                while True:
                    if isinstance(value, list):
                        new_value = random.sample(label_difference_dict[key], len(value))
                    else:
                        new_value = random.sample(label_difference_dict[key], 1)[0]
                    if new_value != value:
                        break
            else:
                new_value = random.sample(keywords_list, 1)[0]
                while new_value == value:
                    new_value = random.sample(keywords_list, 1)[0]

            if isinstance(new_value, list):
                new_value = ', '.join(new_value)
            new_line = f"{key}: {new_value}"
            
            new_params.append(new_line)
    
    new_params_block = ',\n'.join(new_params)
    new_text = original_text[:match.start()] + prefix + new_params_block + suffix + original_text[match.end():]
    
    return new_text

# ================= Model Initialization =================
def initialize_models(config):
    """
    Initialize models by distributing them across different GPUs to maximize memory usage
    Main generation model -> GPU 0
    VLM model -> GPU 1
    """
    # Initialize main model on GPU 0
    llm = LLM(
        model=config.MODEL_PATH,
        max_model_len=4096,
        max_num_seqs=5,
        limit_mm_per_prompt={"image": 2},
        tensor_parallel_size=1,  # Use single GPU
        gpu_memory_utilization=0.4,
    )
    processor = AutoProcessor.from_pretrained(config.MODEL_PATH)

    # Initialize VLM model on GPU 1
    vlm_llm = LLM(
        model=config.BASE_MODEL_PATH,
        max_model_len=4096,
        max_num_seqs=5,
        limit_mm_per_prompt={"image": 1},
        tensor_parallel_size=1,  # Use both GPUs for VLM model
        gpu_memory_utilization=0.4,
    )
    vlm_processor = AutoProcessor.from_pretrained(config.BASE_MODEL_PATH)
    
    # Initialize similarity model on GPU 1 since it's smaller
    similarity_model = SimilarityCalculator(config.SIMILARITY_MODEL_PATH)
    
    # Initialize boxclipper (this usually doesn't need GPU)
    boxclipper = Boxclipper()
    
    print("All models loaded successfully!")
    
    return {
        'model': llm,
        'processor': processor,
        'vlm_model': vlm_llm,
        'vlm_processor': vlm_processor,
        'similarity_model': similarity_model,
        'boxclipper': boxclipper
    }

def post_process_image(image: Image) -> Image:
    width, height = image.size
    resized_height, resized_width = smart_resize(
        height, width, max_pixels=1024 * 28 * 28
    )
    return image.resize((resized_width, resized_height))

def get_multi_images_query(text, image_path1, image_path2):
    placeholders = [{"type": "image", "image": image_path1}, {"type": "image", "image": image_path2}]
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [
                *placeholders,
                {"type": "text", "text": question},
            ],
        },
    ]

    return messages

def generate_with_model(model, processor, prompt, image_paths, stop_token_ids=None):
    """
    Unified function for generating text with a model
    
    Args:
        model: The LLM model instance
        processor: The model's processor
        prompt: Text prompt
        image_paths: Single image path or list of image paths
        stop_token_ids: Optional stop token ids for generation
    
    Returns:
        Generated text response
    """
    if isinstance(image_paths, str):
        image_paths = [image_paths]
    
    # Create messages for the query
    placeholders = [{"type": "image", "image": path} for path in image_paths]
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [
                *placeholders,
                {"type": "text", "text": prompt},
            ],
        },
    ]

    # Process the prompt
    processed_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    
    # Process images
    image_data = [post_process_image(Image.open(path)) for path in image_paths]
    
    # Set sampling parameters
    sampling_params = SamplingParams(
        temperature=0.0, 
        max_tokens=1024, 
        stop_token_ids=stop_token_ids
    )
    
    # Generate response
    outputs = model.generate(
        {
            "prompt": processed_prompt,
            "multi_modal_data": {"image": image_data},
        },
        sampling_params=sampling_params
    )
    
    return outputs[0].outputs[0].text

# ================= Standard Difference Mode =================
def run_standard_difference(config, models):
    """Run standard difference evaluation"""
    config.logger.info("=== Running Standard Difference Mode ===")
    print("=== Running Standard Difference Mode ===")
    
    if os.path.exists(config.TRAIN_RANDOM_FILE):
        with open(config.TRAIN_RANDOM_FILE, 'r') as f:
            random_dict = json.load(f)
    else:
        random_dict = {}

    with open(config.TRAIN_JSONL_PATH, 'r') as train_file:
        if len(random_dict) == 0:
            random_image_list = random.sample(list(train_file), 50)
            for image_path in random_image_list:
                data = json.loads(image_path)
                random_dict[data['image']] = data

                new_text_list = []
                for _ in range(3):
                    input_text = replace_input_parameters(data['conversations'][0]['value'])
                    new_text_list.append(input_text)
                random_dict[data['image']]['new_text_list'] = new_text_list
            with open(config.TRAIN_RANDOM_FILE, 'w') as f:
                json.dump(random_dict, f)

        distance_sum = 0
        for key, value in random_dict.items():
            image_path1 = value['image']
            image_path2 = value['image']

            response_list = []
            for input_text in value['new_text_list']:
                response = generate_with_model(
                    models['model'],
                    models['processor'],
                    input_text,
                    [image_path1, image_path2]
                )
                response = extract_meme_text(response)
                response_list.append(response)
            
            distance = cal_distance_standard(response_list, extract_meme_text(value['conversations'][1]['value']), models['similarity_model'])
            config.logger.info(f"标准差异计算完成: {image_path1} {image_path2}, 距离: {distance:.4f}")
            print(f"{image_path1} {image_path2} processed, distance: {distance}")
            
            output_path = config.OUTPUT_JSONL_PATH.replace('.jsonl', '_standard.jsonl')
            with open(output_path, 'a') as output_file:
                output_file.write(json.dumps({
                    'image': [image_path1, image_path2],
                    'distance': distance
                }) + '\n')

            distance_sum += distance

        average_distance = distance_sum / len(random_dict)
        config.logger.info(f"标准差异模式完成，处理了 {len(random_dict)} 个样本，平均距离: {average_distance:.4f}")
        print(f"Processed {len(random_dict)} samples")
        with open(output_path, 'a') as output_file:
            output_file.write(json.dumps({
                'average_distance': average_distance
            }) + '\n')

        return {
            'average_distance': average_distance
        }

def cal_distance_standard(response_list, label, calculator):
    """Calculate standard distance between responses and label"""
    if not response_list or not label:
        return 0.0
        
    distances = []

    for response in response_list:
        if response is None or label is None:
            continue
        similarity = calculator.calculate(response, label)
        distance = 1 - similarity
        distances.append(distance)
    
    return sum(distances) / len(distances) if distances else 0.0

# ================= Classification Functions =================
def parse_classification_response(response):
    categories = {
        'emotion': None,
        'intention': None,
        'scene_theme': None,
        'style': None
    }
    
    if not response:
        return categories
    
    emotion_match = re.search(r'Emotion Category:\s*([^\n\r]+)', response, re.IGNORECASE)
    if emotion_match:
        categories['emotion'] = emotion_match.group(1).strip()
    
    intention_match = re.search(r'Intention Category:\s*([^\n\r]+)', response, re.IGNORECASE)
    if intention_match:
        categories['intention'] = intention_match.group(1).strip()
    
    scene_match = re.search(r'Scene or Theme:\s*(\d+)\.\s*([^\n\r]+)', response, re.IGNORECASE)
    if scene_match:
        number = int(scene_match.group(1))
        category = scene_match.group(2).strip()
        if 1 <= number <= len(label_dict['Scene or Theme']):
            categories['scene_theme'] = category
    
    style_match = re.search(r'Style Preference:\s*([^\n\r]+)', response, re.IGNORECASE)
    if style_match:
        categories['style'] = style_match.group(1).strip()
    
    return categories

def calculate_category_match(predicted, original, valid_options):
    if not predicted or not original:
        return False
    
    predicted_lower = predicted.lower().strip()
    original_lower = str(original).lower().strip()
    
    if predicted_lower == original_lower:
        return True
    
    if predicted_lower in original_lower:
        return True
    
    if original_lower in predicted_lower:
        return True
    
    for option in valid_options:
        if option.lower() == predicted_lower:
            if option.lower() == original_lower or option.lower() in original_lower or original_lower in option.lower():
                return True
    
    return False

def calculate_scene_theme_ratio(predicted, original, valid_options):
    if not original:
        return 0.0
        
    original_lower = str(original).lower().strip()
    original_themes = []
    
    for theme in valid_options:
        if theme.lower() in original_lower:
            original_themes.append(theme.lower())
    
    if not original_themes:
        return 0.0
    
    if not predicted:
        return 0.0
        
    predicted_lower = predicted.lower().strip()
    matched_themes = 0
    
    for original_theme in original_themes:
        if (predicted_lower == original_theme or 
            predicted_lower in original_theme or 
            original_theme in predicted_lower):
            matched_themes = 1
            break
    
    return matched_themes / len(original_themes)

# ================= Scoring Functions =================
def parse_score_response(response):
    scores = {
        'humor': None,
        'relevance': None,
        'originality': None
    }
    
    if not response:
        return scores
    
    humor_match = re.search(r'Humor:\s*(\d+(?:\.\d+)?)', response, re.IGNORECASE)
    if humor_match:
        scores['humor'] = float(humor_match.group(1))
    
    relevance_match = re.search(r'Relevance:\s*(\d+(?:\.\d+)?)', response, re.IGNORECASE)
    if relevance_match:
        scores['relevance'] = float(relevance_match.group(1))
    
    originality_match = re.search(r'Originality:\s*(\d+(?:\.\d+)?)', response, re.IGNORECASE)
    if originality_match:
        scores['originality'] = float(originality_match.group(1))
    
    return scores

def parse_human_ai_response(response):
    if not response:
        return None
    
    response_lower = response.lower()
    
    if 'human' in response_lower and 'ai' not in response_lower:
        return 'human'
    elif 'ai' in response_lower and 'human' not in response_lower:
        return 'ai'
    elif 'artificial intelligence' in response_lower:
        return 'ai'
    elif 'generated' in response_lower:
        return 'ai'
    
    return 'unknown'

# ================= Main Processing Functions =================
def process_single_sample(data, models, mode, config):
    try:
        image_path = data['image']
        label = data['label']
        detections = data['detections']
        inpainting_path = data['inpainting']
        human_input = next(c['value'] for c in data['conversations'] if c['from'] == 'human')
        label_text = next(c['value'] for c in data['conversations'] if c['from'] == 'gpt')
        
        # 记录处理开始
        config.logger.info(f"开始处理样本: {image_path}")
        
        # Generate response using unified function
        if isinstance(image_path, list):
            response = generate_with_model(
                models['model'],
                models['processor'],
                human_input,
                image_path
            )
        else:
            response = generate_with_model(
                models['model'],
                models['processor'],
                human_input,
                image_path
            )
        
        generated_meme = extract_meme_text(response)
        label_meme = extract_meme_text(label_text)
        similarity = models['similarity_model'].calculate(generated_meme, label_meme)
        
        meme_section = re.search(r'Text on the Meme:\s*\n(.*)', response, re.DOTALL)
        response_text = meme_section.group(1).strip() if meme_section else ""
        
        # 使用唯一的输出目录，避免并行冲突
        unique_output_dir = os.path.join(config.unique_output_dir, mode)
        os.makedirs(unique_output_dir, exist_ok=True)
        
        # 生成唯一的文件名前缀，避免文件名冲突
        unique_prefix = f"{image_path.split('/')[-1] if isinstance(image_path, str) else image_path[1].split('/')[-1]}_{str(uuid.uuid4())[:8]}"
        
        new_image_path = models['boxclipper']._process_single_image(
            image_path=inpainting_path,
            text=response_text,
            detections=detections,
            output_dir=unique_output_dir,
            prefix=unique_prefix
        )
        
        config.logger.info(f"图像生成完成: {new_image_path}")
        
        if mode == 'reclassify':
            return process_reclassification(data, models, new_image_path, response, response_text, 
                                            generated_meme, label_meme, similarity, human_input, label)
        elif mode == 'score':
            return process_scoring(data, models, new_image_path, response, response_text,
                                generated_meme, label_meme, similarity, human_input, label)
        
    except Exception as e:
        print(f"Error processing sample {data.get('id', 'unknown')}: {str(e)}")
        return None

def process_reclassification(data, models, new_image_path, response, response_text, 
                           generated_meme, label_meme, similarity, human_input, label):
    classification_prompt = f"""Please classify this meme based on its content and text across multiple dimensions.

        1. Emotion Category - What emotion does this meme primarily convey? (Choose one):
        {chr(10).join([f"   - {emotion}" for emotion in label_dict['Emotion Category']])}

        2. Intention Category - What is the primary intention behind this meme? (Choose one):
        {chr(10).join([f"   - {intention}" for intention in label_dict['Intention Category']])}

        3. Scene or Theme - What themes or scenes are relevant to this meme? (Choose the most appropriate number, no more than three):
        {chr(10).join([f"   {i+1}. {theme}" for i, theme in enumerate(label_dict['Scene or Theme'])])}

        4. Style Preference - What style best describes this meme? (Choose one):
        {chr(10).join([f"   - {style}" for style in label_dict['Style Preference']])}

        Please respond in the following format:
        Emotion Category: [your choice]
        Intention Category: [your choice]  
        Scene or Theme: [number]. [category name]
        Style Preference: [your choice]"""

    try:
        classification_response = generate_with_model(
            models['vlm_model'],
            models['vlm_processor'],
            classification_prompt,
            new_image_path
        )
        print(f"Classification response: {classification_response}")
    except Exception as e:
        print(f"Error in classification: {str(e)}")
        classification_response = "Classification failed"
    
    parsed_categories = parse_classification_response(classification_response)
    original_classification = label
    
    emotion_match = calculate_category_match(
        parsed_categories['emotion'], original_classification, label_dict['Emotion Category']
    )
    
    intention_match = calculate_category_match(
        parsed_categories['intention'], original_classification, label_dict['Intention Category']
    )
    
    scene_theme_ratio = calculate_scene_theme_ratio(
        parsed_categories['scene_theme'], original_classification, label_dict['Scene or Theme']
    )
    
    style_match = calculate_category_match(
        parsed_categories['style'], original_classification, label_dict['Style Preference']
    )
    
    classification_match = emotion_match or intention_match or (scene_theme_ratio > 0) or style_match
    
    return {
        'image_path': data['image'],
        'human_input': human_input,
        'generated_response': response,
        'generated_meme': generated_meme,
        'label_meme': label_meme,
        'similarity': similarity,
        'classification_response': classification_response,
        'parsed_categories': parsed_categories,
        'selected_category': parsed_categories['scene_theme'],
        'original_classification': original_classification,
        'classification_match': classification_match,
        'emotion_match': emotion_match,
        'intention_match': intention_match,
        'scene_theme_match': scene_theme_ratio,
        'style_match': style_match
    }

def process_scoring(data, models, new_image_path, response, response_text,
                   generated_meme, label_meme, similarity, human_input, label):
    scoring_prompt = create_scoring_prompt()
    human_ai_prompt = create_human_ai_prompt()
    
    try:
        scoring_response = generate_with_model(
            models['vlm_model'],
            models['vlm_processor'],
            scoring_prompt,
            new_image_path
        )
        print(f"Scoring response: {scoring_response}")
        
        human_ai_response = generate_with_model(
            models['vlm_model'],
            models['vlm_processor'],
            human_ai_prompt,
            new_image_path
        )
        print(f"Human/AI detection response: {human_ai_response}")
    except Exception as e:
        print(f"Error in evaluation: {str(e)}")
        scoring_response = "Scoring failed"
        human_ai_response = "Human/AI detection failed"
    
    scores = parse_score_response(scoring_response)
    human_ai_prediction = parse_human_ai_response(human_ai_response)
    
    return {
        'image_path': data['image'],
        'human_input': human_input,
        'generated_response': response,
        'generated_meme': generated_meme,
        'label_meme': label_meme,
        'similarity': similarity,
        'scoring_response': scoring_response,
        'human_ai_response': human_ai_response,
        'humor_score': scores['humor'],
        'relevance_score': scores['relevance'],
        'originality_score': scores['originality'],
        'human_ai_prediction': human_ai_prediction,
        'original_label': label,
        'output_path': new_image_path
    }

def create_scoring_prompt():
    return """Please evaluate this meme on the following three dimensions using a scale from 1 to 5:

1. Humor - How funny or amusing is this meme? Consider wit, cleverness, and entertainment value.
   (1 = Not funny at all, 5 = Extremely hilarious)

2. Relevance - How relevant is this meme to current trends, situations, or relatable experiences?
   (1 = Completely irrelevant, 5 = Highly relevant and timely)

3. Originality - How creative and original is this meme? Consider uniqueness and innovation.
   (1 = Very generic/cliché, 5 = Highly original and creative)

Please respond in the following format:
Humor: [score]
Relevance: [score]  
Originality: [score]

Brief explanation: [your reasoning]"""

def create_human_ai_prompt():
    return """Based on the content, style, and characteristics of this meme, please determine whether it was likely created by a human or generated by AI.

Consider factors such as:
- Creativity and humor quality
- Cultural references and context understanding
- Language patterns and expressions
- Visual-text integration
- Overall coherence and relevance

Please respond with either "Human" or "AI" followed by a brief explanation of your reasoning.

Format:
Prediction: [Human/AI]
Reasoning: [your explanation]"""

def run_reclassify_mode(config, models):
    """Run reclassification evaluation"""
    config.logger.info("=== Running Reclassification Mode ===")
    print("=== Running Reclassification Mode ===")
    
    all_scores = []
    results = []
    classification_matches = []
    emotion_matches = []
    intention_matches = []
    scene_theme_matches = []
    style_matches = []
    
    output_path = config.OUTPUT_JSONL_PATH.replace('.jsonl', '_reclassify.jsonl')
    
    with open(config.TEST_JSONL_PATH, 'r') as test_file, \
         open(output_path, 'w') as output_file:
        
        very_start_time = time.time()
        for idx, line in enumerate(test_file):
            start_time = time.time()
            data = json.loads(line)
            result = process_single_sample(data, models, 'reclassify', config)
            
            if result:
                all_scores.append(result['similarity'])
                classification_matches.append(result['classification_match'])
                emotion_matches.append(result['emotion_match'])
                intention_matches.append(result['intention_match'])
                scene_theme_matches.append(result['scene_theme_match'])
                style_matches.append(result['style_match'])
                
                results.append(result)
                output_file.write(json.dumps(result) + '\n')
                
                end_time = time.time()
                sample_time = end_time - start_time
                total_time = end_time - very_start_time
                
                # 记录详细日志
                config.logger.info(f"样本 {idx+1} 处理完成 - 相似度: {result['similarity']:.4f}, 分类匹配: {result['classification_match']}, 耗时: {sample_time:.2f}s")
                print(f"Processed {len(results)} samples in {sample_time:.2f} seconds")
                print(f"Total time: {total_time:.2f} seconds")
    
    # Calculate and output results
    if all_scores:
        average_similarity = np.mean(all_scores)
        print(f"\nAverage similarity: {average_similarity:.4f}")
        
    if classification_matches:
        overall_accuracy = np.mean(classification_matches)
        print(f"Overall classification accuracy: {overall_accuracy:.4f} ({sum(classification_matches)}/{len(classification_matches)})")
        
    if emotion_matches:
        emotion_accuracy = np.mean(emotion_matches)
        print(f"Emotion category accuracy: {emotion_accuracy:.4f} ({sum(emotion_matches)}/{len(emotion_matches)})")
        
    if intention_matches:
        intention_accuracy = np.mean(intention_matches)
        print(f"Intention category accuracy: {intention_accuracy:.4f} ({sum(intention_matches)}/{len(intention_matches)})")
        
    if scene_theme_matches:
        scene_theme_avg_ratio = np.mean(scene_theme_matches)
        scene_theme_perfect_matches = sum(1 for ratio in scene_theme_matches if ratio == 1.0)
        print(f"Scene/Theme average ratio: {scene_theme_avg_ratio:.4f} (perfect matches: {scene_theme_perfect_matches}/{len(scene_theme_matches)})")
        
    if style_matches:
        style_accuracy = np.mean(style_matches)
        print(f"Style preference accuracy: {style_accuracy:.4f} ({sum(style_matches)}/{len(style_matches)})")

    return {
        'overall_accuracy': overall_accuracy,
        'emotion_accuracy': emotion_accuracy,
        'intention_accuracy': intention_accuracy,
        'scene_theme_avg_ratio': scene_theme_avg_ratio,
        'style_accuracy': style_accuracy
    }

def run_scoring_mode(config, models):
    """Run scoring evaluation"""
    config.logger.info("=== Running Scoring Mode ===")
    print("=== Running Scoring Mode ===")
    
    all_scores = []
    results = []
    humor_scores = []
    relevance_scores = []
    originality_scores = []
    human_ai_predictions = []
    
    output_path = config.OUTPUT_JSONL_PATH.replace('.jsonl', '_scoring.jsonl')
    
    with open(config.TEST_JSONL_PATH, 'r') as test_file, \
         open(output_path, 'w') as output_file:

        very_start_time = time.time()
        
        # calculate the time for each sample
        for idx, line in enumerate(test_file):
            start_time = time.time()
            data = json.loads(line)
            result = process_single_sample(data, models, 'score', config)
            
            if result:
                all_scores.append(result['similarity'])
                if result['humor_score'] is not None:
                    humor_scores.append(result['humor_score'])
                if result['relevance_score'] is not None:
                    relevance_scores.append(result['relevance_score'])
                if result['originality_score'] is not None:
                    originality_scores.append(result['originality_score'])
                if result['human_ai_prediction'] is not None:
                    human_ai_predictions.append(result['human_ai_prediction'])
                
                results.append(result)
                output_file.write(json.dumps(result) + '\n')
                
                end_time = time.time()
                sample_time = end_time - start_time
                total_time = end_time - very_start_time
                
                # 记录详细日志
                config.logger.info(f"样本 {idx+1} 评分完成 - 相似度: {result['similarity']:.4f}, 幽默: {result.get('humor_score', 'N/A')}, 相关性: {result.get('relevance_score', 'N/A')}, 原创性: {result.get('originality_score', 'N/A')}, 耗时: {sample_time:.2f}s")
                print(f"Processed {len(results)} samples in {sample_time:.2f} seconds")
                print(f"Total time: {total_time:.2f} seconds")
    
    # Calculate and output results
    if all_scores:
        average_similarity = np.mean(all_scores)
        print(f"\nAverage similarity: {average_similarity:.4f}")
    
    if humor_scores:
        avg_humor = np.mean(humor_scores)
        print(f"Average Humor score: {avg_humor:.2f} (samples: {len(humor_scores)})")
    
    if relevance_scores:
        avg_relevance = np.mean(relevance_scores)
        print(f"Average Relevance score: {avg_relevance:.2f} (samples: {len(relevance_scores)})")
    
    if originality_scores:
        avg_originality = np.mean(originality_scores)
        print(f"Average Originality score: {avg_originality:.2f} (samples: {len(originality_scores)})")
    
    if human_ai_predictions:
        human_count = human_ai_predictions.count('human')
        ai_count = human_ai_predictions.count('ai')
        unknown_count = human_ai_predictions.count('unknown')
        total = len(human_ai_predictions)
        
        print(f"\n=== Human vs AI Detection Results ===")
        print(f"Predicted as Human: {human_count}/{total} ({human_count/total*100:.1f}%)")
        print(f"Predicted as AI: {ai_count}/{total} ({ai_count/total*100:.1f}%)")
        print(f"Unknown: {unknown_count}/{total} ({unknown_count/total*100:.1f}%)")

    return {
        'average_similarity': average_similarity,
        'avg_humor': avg_humor,
        'avg_relevance': avg_relevance,
        'avg_originality': avg_originality,
        'human_count': human_count,
        'ai_count': ai_count,
        'unknown_count': unknown_count,
        'total': total,
        'human_percentage': human_count/total,
        'ai_percentage': ai_count/total,
        'unknown_percentage': unknown_count/total
    }

# ================= Main Function =================
def main():
    parser = argparse.ArgumentParser(description='Unified VLM Inference Script')
    parser.add_argument('--model_path', type=str, required=True,
                      help='Path to the model')
    parser.add_argument('--test_jsonl', type=str, required=True,
                      help='Path to the test JSONL file')
    parser.add_argument('--output_jsonl', type=str, required=True,
                      help='Path to save the output JSONL file')
    args = parser.parse_args()
    
    # Initialize configuration
    config = Config(args.model_path, args.test_jsonl, args.output_jsonl)
    
    # Initialize models
    config.logger.info("开始初始化模型...")
    print("Initializing models...")
    models = initialize_models(config)
    
    # Run all three modes
    config.logger.info("开始运行所有评估模式...")
    print("\nRunning all evaluation modes...")

    # record the whole time
    very_start_time = time.time()
    start_time = time.time()
    # 1. Standard Difference
    config.logger.info("开始标准差异模式...")
    difference_result = run_standard_difference(config, models)
    end_time = time.time()
    mode_time = end_time - start_time
    config.logger.info(f"标准差异模式完成，耗时: {mode_time:.2f} 秒")
    print(f"Standard Difference Mode completed in {mode_time:.2f} seconds")

    # 2. Reclassification
    start_time = time.time()
    config.logger.info("开始重新分类模式...")
    reclassification_result = run_reclassify_mode(config, models)
    end_time = time.time()
    mode_time = end_time - start_time
    config.logger.info(f"重新分类模式完成，耗时: {mode_time:.2f} 秒")
    print(f"Reclassification Mode completed in {mode_time:.2f} seconds")

    # 3. VLM Scoring
    start_time = time.time()
    config.logger.info("开始评分模式...")
    scoring_result = run_scoring_mode(config, models)
    end_time = time.time()
    mode_time = end_time - start_time
    config.logger.info(f"评分模式完成，耗时: {mode_time:.2f} 秒")
    print(f"Scoring Mode completed in {mode_time:.2f} seconds")
    
    total_time = time.time() - very_start_time
    config.logger.info(f"所有评估完成！总耗时: {total_time:.2f} 秒")
    print(f"\nAll evaluations completed!")
    print(f"All evaluations completed in {total_time:.2f} seconds")

    # 记录最终结果
    config.logger.info(f"标准差异模式结果: {difference_result}")
    config.logger.info(f"重新分类模式结果: {reclassification_result}")
    config.logger.info(f"评分模式结果: {scoring_result}")
    
    print(f"Standard Difference Mode result: {difference_result}")
    print(f"Reclassification Mode result: {reclassification_result}")
    print(f"Scoring Mode result: {scoring_result}")
    
    # 保存最终结果到日志文件
    config.logger.info("=== 最终评估结果汇总 ===")
    config.logger.info(f"总处理时间: {total_time:.2f} 秒")
    config.logger.info(f"输出目录: {config.unique_output_dir}")
    config.logger.info(f"日志文件: {config.logger.handlers[0].baseFilename}")

if __name__ == "__main__":
    main() 