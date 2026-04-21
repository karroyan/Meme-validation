import os
from PIL import Image, ImageDraw, ImageFont
from typing import List, Tuple, Optional
import uuid
import re
import json
import ast
from Textadder_CPU import TextAdder
from Azuregpt import azure_gpt4o
from runtime_config import get_env, get_required_env

class Boxclipper:

    def __init__(self, detection_path=None, split_text_sysp_path=None, map_location_sysp_path=None):
        if detection_path:
            # if provided detection db path, then load the db
            self.detections_db = self._load_detections(detection_path)
        else:
            # if not provided detection db path, then the detections and texts should be seperately inputed
            self.detections_db = None

        self.text_adder = TextAdder()
        self.split_text_sysp_path = split_text_sysp_path if split_text_sysp_path else get_required_env('MEME_SPLIT_TEXT_SYSTEM_PROMPT')
        self.map_location_sysp_path = map_location_sysp_path if map_location_sysp_path else get_required_env('MEME_MAP_LOCATION_SYSTEM_PROMPT')

    def remove_box_labels(self, text):
        return re.sub(r'box\d+:', '', text)

    def extract_json_from_string(self, text):
        match = re.search(r'\[.*\]', text, re.DOTALL)  # 匹配 JSON 列表
        if match:
            json_str = match.group(0)
            return json.loads(json_str)  # 解析为列表
        return None
    
    def _load_detections(self, detection_path) -> dict[str, list]:
        """加载检测框数据库"""
        db = {}
        with open(detections_path, 'r') as f:
            for line in f:
                data = json.loads(line)
                db[data['image_path']] = [
                    {
                        'bbox': [int(x) for x in d['bbox']],  # 转换为整数
                        'text': d['text']
                    } for d in data['detections']
                ]
        return db

    def _process_single_image(self, image_path: str, text: str, 
                             output_dir: str, prefix: str, detections: dict =None) -> str:

        """处理单个图文合成"""
        if detections is None:
            if self.detections_db is None:
                raise ValueError("No detections provided and no detections db path provided")
            else:
                detections = self.detections_db.get(image_path, [])
        else:
            detections = detections
        
        # 解析生成文本
        blocks = re.split(r'(box\d+:)', text)[1:]  # 分割后会得到交替的box编号和内容块  

        # 处理成对的box编号和内容  
        text_blocks = []  
        for i in range(0, len(blocks), 2):  
            box_content = blocks[i+1].strip()  # 获取内容并去除首尾空格  
            text_blocks.append(box_content)  

        print(text_blocks)  
        
        # 构建检测框和文本列表
        formatted_detections = []
        formatted_texts = []
        
        for i, d in enumerate(detections):
            if i < len(text_blocks):
                formatted_detections.append(d['bbox'])
                formatted_texts.append(text_blocks[i])
        
        # 处理剩余文本
        if len(text_blocks) > len(detections):
            remaining_text = "\n".join(text_blocks[len(detections):])
            if detections:
                formatted_texts[-1] += "\n" + remaining_text
            else:
                # 如果没有检测框，创建默认区域
                formatted_detections = [[0, 0, 100, 100]]  # 默认检测框
                formatted_texts = [remaining_text]
        detections = [tuple(det) for det in formatted_detections]
        
        
        # 调用绘图函数
        output_path = self.text_adder.generate_image_with_text(
            uid=prefix,
            base_image=image_path,
            font_type=get_env('MEME_FONT_TYPE', 'DejaVuSans.ttf'),
            detections=detections,
            texts=formatted_texts,
            output_dir=output_dir,
            outline_width=1,
            bold=True,
            x_first=False,
            not_size=False
        )
        return output_path

    def _process_single_image_with4o(self, boxed_image_path: str, inpaiting_image_path: str, text: str,
                             output_dir: str, prefix: str='', detections: dict =None) -> str:
        """处理单个图文合成,用4o来拆分"""      
        a = azure_gpt4o() 

        if detections is None:
            if self.detections_db is None:
                raise ValueError("No detections provided and no detections db path provided")
            else:
                detections = self.detections_db.get(image_path, [])
        else:
            detections = detections

        original_detections = [d['bbox'] for d in detections]
        bbox_dict = {str(i+1): bbox for i, bbox in enumerate(original_detections)}
    
        text = self.remove_box_labels(text)
        filename = os.path.basename(boxed_image_path)  
        match = re.search(r"\((\d+)\)", filename)
        if match:
            number = match.group(1) 
            new_filename = f"image_{number}.jpg" 
        else:
            print("未找到数字")
        gpt_image_path = boxed_image_path
        prompt_1 = f"""
            text:{text}
            bbox_dict:{bbox_dict}
            """
        response = a.gpt4o_img_path(prompt_1, gpt_image_path, self.split_text_sysp_path)
        result = self.extract_json_from_string(response) 
        if result == None:
            result = ast.literal_eval(response)

        prompt_2 = f"""
            text_list:{result}
            bbox_dict:{bbox_dict}
            """
        response = a.gpt4o_img_path(prompt_2, gpt_image_path, self.map_location_sysp_path)
        final_result = self.extract_json_from_string(response) 
        if final_result == None:
            final_result = ast.literal_eval(response)
        final_result = [item for item in final_result if item["text"].strip() != ""]
       
        # final_detections = [d['bbox'] for d in final_result]
        final_detections = [tuple(det) for det in [d['bbox'] for d in final_result]]
        formatted_texts = [d['text'] for d in final_result]
        # 调用绘图函数
        output_path = self.text_adder.generate_image_with_text(
            uid=prefix,
            base_image=inpainting_image_path,
            font_type=get_env('MEME_FONT_TYPE', 'DejaVuSans.ttf'),
            detections=final_detections,
            texts=formatted_texts,
            output_dir=output_dir,
            outline_width=1,
            bold=True,
            x_first=False,
            not_size=False
        )
        return output_path