import os
from PIL import Image, ImageDraw, ImageFont
from typing import List, Tuple, Optional
import uuid
import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

# 定义图像预处理相关的参数
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

def load_image(image_file, input_size=448, max_num=12):
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    print(f"Processed {len(images)} blocks for image {image_file}")
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values

class TextAdder():
    """
    add text to meme template with detections provided
    the format of text can be defined by the user
    """

    def generate_image_with_text(
        self,
        uid: str,  
        base_image: str,  
        font_type: str,  
        detections: List[Tuple[int, int, int, int]],  
        texts: List[str],  
        output_dir: str = "输出目录",  
        font_sizes: Optional[List[int]] = None,  
        font_colors: Optional[List[Tuple[int, int, int]]] = None,
        outline_colors: Optional[List[Tuple[int, int, int]]] = None,  
        outline_width: Optional[int] = 2,
        alignments: Optional[List[str]] = None,  
        bold: bool = False,  
        italic: bool = False, 
        not_size: bool = False, 
        x_first: bool = False,
    ):  
        """  
        在底图上添加文本并保存生成的图片。支持用户自定义字体大小、颜色、对齐方式等。  
        """  
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)  

        # 加载底图（假设底图路径是根据 base_image 生成的）  
        image_path = base_image  
        if not os.path.exists(image_path):  
            raise FileNotFoundError(f"Base image not found: {image_path}")  

        image = Image.open(image_path)  

        draw = ImageDraw.Draw(image)  

        # 加载字体（假设字体文件在 fonts 目录下）  
        font_dir = os.environ.get("MEME_FONT_DIR", "./font")
        font_path = os.path.join(font_dir, font_type)  
        if not os.path.exists(font_path):  
            raise FileNotFoundError(f"Font not found: {font_path}")  

        # 初始化默认值  
        if font_sizes is None:  
            font_sizes = [None] * len(texts)  # 动态调整字体大小  
        if font_colors is None:  
            font_colors = [None] * len(texts)  # 使用反色  
        if outline_colors is None:  
            outline_colors = [None] * len(texts)  # 使用反色 
        if alignments is None:  
            alignments = ["center"] * len(texts)  # 默认居中  

        # 遍历检测框和文本  
        for i, (detection, text) in enumerate(zip(detections, texts)):  
            if x_first:
                (startX, startY, endX, endY) = detection
            else:
                (startY, startX, endY, endX) = detection  

            if not_size:
                # 计算文本框的宽度和高度             
                startX=(startX/1000)*image.width
                endX=(endX/1000)*image.width
                startY=(startY/1000)*image.height
                endY=(endY/1000)*image.height
            
            # 计算文本框的宽度和高度
            box_width = endX - startX  
            box_height = endY - startY
            # 检查并调整 x 坐标  
            if startX < 3:  
                startX = 3  
                if endX <= startX:  # 确保框存在  
                    endX = startX + 3  
            elif endX > image.width - 3:  
                endX = image.width - 3  
                if startX >= endX:  # 确保框存在  
                    startX = endX - 3  

            # 检查并调整 y 坐标  
            if startY < 3:  
                startY = 3  
                if endY <= startY:  # 确保框存在  
                    endY = startY + 3  
            elif endY > image.height - 3:  
                endY = image.height - 3  
                if startY >= endY:  # 确保框存在  
                    startY = endY - 3 

            # draw.rectangle([startX, startY, endX, endY], outline="red", width=2)  

            # 动态调整字体大小（如果未指定字体大小）  
            if font_sizes[i] is None:  
                font_size = 8  # 初始字体大小  
                max_font_size = min(box_width, box_height) * 2  # 最大字体大小（基于文本框尺寸）  

                # 逐步增加字体大小，直到文本超出文本框或达到最大字体大小  
                while font_size < max_font_size:  
                    font = ImageFont.truetype(font_path, font_size)  
                    lines = []  
                    current_line = ""  
                    words = text.split()  
                    
                    for word in words:  
                        test_line = f"{current_line} {word}".strip()  
                        if draw.textsize(test_line, font=font)[0] <= box_width:  
                            current_line = test_line  
                        else:  
                            if current_line:  
                                lines.append(current_line)  
                            current_line = word  

                    if current_line:  
                        lines.append(current_line)  

                    # 计算文本的总高度和每行最大宽度
                    text_width = max(draw.textsize(line, font=font)[0] for line in lines)
                    text_height = sum(font.getsize(line)[1] for line in lines)

                    if text_width > box_width or text_height > box_height:  
                        break  

                    font_size += 1  

                # 退回到最后一个合适的字体大小  
                font_size -= int(font_size/5)
            else:  
                font_size = font_sizes[i]  

            # 加载字体（支持加粗和斜体）  
            try:  
                if bold and italic:  
                    font_path_variant = os.path.join(font_path.replace(".ttf", "-BoldItalic.ttf"))  
                elif bold:  
                    font_path_variant = os.path.join(font_path.replace(".ttf", "-Bold.ttf"))  
                elif italic:  
                    font_path_variant = os.path.join(font_path.replace(".ttf", "-Italic.ttf"))  
                else:  
                    font_path_variant = font_path  

                font = ImageFont.truetype(font_path_variant, font_size)  
            except Exception as e:  
                print(f"加载字体失败: {e}")
                breakpoint()  
                font = ImageFont.load_default()  

            # 计算文本位置并绘制文本  
            if font_colors[i] is None:  
                # 获取文本框区域的平均颜色  
                box_region = image.crop((startX, startY, endX, endY))  
                average_color = box_region.resize((1, 1)).getpixel((0, 0))  
                # 获取与背景颜色对比的字体颜色  
                font_color = self.get_contrasting_color(average_color)  
            else:  
                font_color = font_colors[i]
            #描边颜色
            if outline_colors[i] is None:
                # 判断 font_color 是否更接近黑色
                if self.is_color_close_to_black(font_color):  
                    outline_color = (255,255,255)  
                else:  
                    outline_color = (0,0,0)
            else:  
                outline_color = outline_colors[i]

            # 重新计算文本并缩小字体直到适应文本框
            lines = []  
            current_line = ""  
            words = text.split()  
            for word in words:  
                test_line = f"{current_line} {word}".strip()  
                if draw.textsize(test_line, font=font)[0] <= box_width:  
                    current_line = test_line  
                else:  
                    if current_line:  
                        lines.append(current_line)  
                    current_line = word  

            if current_line:  
                lines.append(current_line)  

            # 设定最大字体大小为36  
            max_font_size = 36  

            # 计算每行文本的最大宽度和总高度  
            text_width = max(draw.textsize(line, font=font)[0] for line in lines)  
            text_height = sum(font.getsize(line)[1] for line in lines)  

            while text_width > box_width or text_height > box_height:  
                if font_size > max_font_size:  
                    font_size = max_font_size  # 强制设置为最大字体大小  
                    font = ImageFont.truetype(font_path_variant, font_size)  
                    break  # 停止调整，避免进一步减小  

                font_size -= 1  # 缩小字体  
                font = ImageFont.truetype(font_path_variant, font_size)  
                lines = []  
                current_line = ""  
                for word in words:  
                    test_line = f"{current_line} {word}".strip()  
                    if draw.textsize(test_line, font=font)[0] <= box_width:  
                        current_line = test_line  
                    else:  
                        if current_line:  
                            lines.append(current_line)  
                        current_line = word  
                if current_line:  
                    lines.append(current_line)  

                text_width = max(draw.textsize(line, font=font)[0] for line in lines)  
                text_height = sum(font.getsize(line)[1] for line in lines)  

            # 在给定文本框内绘制多行文本  
            self.draw_multiline_text_with_outline(draw, (startX, startY), text, font, box_width, font_color, outline_color=outline_color, outline_width=outline_width, alignment=alignments[i])  
        # 生成唯一的文件名，包含进程ID和时间戳，确保并行安全
        import time
        process_id = os.getpid()
        timestamp = int(time.time() * 1000)  # 毫秒级时间戳
        output_filename = f"output_image_{uid}_pid{process_id}_{timestamp}_{uuid.uuid4().hex[:8]}.jpg"  
        output_path = os.path.join(output_dir, output_filename)  
        image.save(output_path)  #从这里可以得到图片或者现在可以从输出路径取

        print(f"图片已保存到: {output_path}")  
        return output_path  


    def draw_multiline_text_with_outline(self, draw, position, text, font, max_width, fill,  
                                        outline_color="black", outline_width=2, line_spacing=5,  
                                        alignment="center"):  # 默认居中 
        """  
        绘制带描边的多行文本，支持左对齐、右对齐和居中对齐。  
        """  
        lines = []  
        words = text.split()  
        current_line = ""  

        for word in words:  
            test_line = f"{current_line} {word}".strip()  
            if draw.textsize(test_line, font=font)[0] <= max_width:  
                current_line = test_line  
            else:  
                if current_line:  
                    lines.append(current_line)  
                current_line = word  

        if current_line:  
            lines.append(current_line)  

        x, y = position  
        y_offset = 0  
        for line in lines:  
            line_width = draw.textsize(line, font=font)[0]  
            if alignment == "center":  
                x_offset = (max_width - line_width) / 2  
            elif alignment == "right":  
                x_offset = max_width - line_width  
            else:  # 默认或 "left"  
                x_offset = 0  

            x_position = x + x_offset  # 计算实际的 x 坐标  

            # 绘制描边  
            for dx, dy in [(0, -outline_width), (0, outline_width),  
                        (-outline_width, 0), (outline_width, 0),  
                        (-outline_width, -outline_width), (-outline_width, outline_width),  
                        (outline_width, -outline_width), (outline_width, outline_width)]:  
                draw.text((x_position + dx, y + y_offset + dy), line, font=font, fill=outline_color)  

            # 绘制文本  
            draw.text((x_position, y + y_offset), line, font=font, fill=fill)  
            y_offset += font.getsize(line)[1] + line_spacing

    def get_contrasting_color(self, color):  
        """  
        根据给定的背景颜色计算反色，并进一步增强与背景颜色的对比度。  
        Args:  
            color: RGB 元组，例如 (255, 255, 255)  
        Returns:  
            选择的颜色元组。  
        """  
        # 计算颜色的亮度（luminance）  
        def calculate_luminance(color):  
            r, g, b = color  
            r = r / 255.0  
            g = g / 255.0  
            b = b / 255.0  
            r = r / 12.92 if r <= 0.03928 else ((r + 0.055) / 1.055) ** 2.4  
            g = g / 12.92 if g <= 0.03928 else ((g + 0.055) / 1.055) ** 2.4  
            b = b / 12.92 if b <= 0.03928 else ((b + 0.055) / 1.055) ** 2.4  
            return 0.2126 * r + 0.7152 * g + 0.0722 * b  

        # 计算对比度  
        def calculate_contrast(color1, color2):  
            luminance1 = calculate_luminance(color1)  
            luminance2 = calculate_luminance(color2)  
            if luminance1 > luminance2:  
                return (luminance1 + 0.05) / (luminance2 + 0.05)  
            else:  
                return (luminance2 + 0.05) / (luminance1 + 0.05)  

        # 计算反色  
        inverted_color = tuple(255 - c for c in color[:3])  # 只处理 RGB  

        # 计算反色与背景颜色的对比度  
        contrast = calculate_contrast(color, inverted_color)  

        # 如果对比度不足，调整反色的亮度以增强对比度  
        min_contrast = 4.5  # WCAG 标准的最小对比度  
        if contrast < min_contrast:  
            background_luminance = calculate_luminance(color)  
            if background_luminance > 0.5:  # 背景较亮，使用黑色  
                inverted_color = (0, 0, 0)  
            else:  # 背景较暗，使用白色  
                inverted_color = (255, 255, 255)  

        return inverted_color  

    def is_color_close_to_black(self, color, threshold=0.5):  
        """  
        判断颜色是否接近黑色  

        Args:  
            color: 颜色，可以是颜色名称字符串，也可以是 RGB 元组  
            threshold: 亮度阈值，0 到 1 之间，值越小越接近黑色  

        Returns:  
            True 如果颜色接近黑色，否则 False  
        """  
        try:  
            # 将颜色转换为 RGB 元组  
            rgb = color 
        except ValueError:  
            print(f"Invalid color format: {color}")  
            return False  

        # 计算颜色的亮度 (Luma)  
        # 亮度计算公式: Y = 0.299 * R + 0.587 * G + 0.114 * B  
        luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]  

        # 将亮度值归一化到 0 到 1 之间  
        normalized_luma = luma / 255.0  

        # 如果亮度低于阈值，则认为颜色接近黑色  
        return normalized_luma < threshold