import random
import string

class RandomStringGenerator:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "length": ("INT", {"default": 8, "min": 1, "max": 256, "step": 1}),
                "include_digits": ("BOOLEAN", {"default": True}),
                "include_uppercase": ("BOOLEAN", {"default": True}),
                "include_lowercase": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}), # 用于触发重新运行
            },
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "generate"
    CATEGORY = "CustomNodes/Text"

    def generate(self, length, include_digits, include_uppercase, include_lowercase, seed):
        chars = ""
        if include_digits:
            chars += string.digits
        if include_uppercase:
            chars += string.ascii_uppercase
        if include_lowercase:
            chars += string.ascii_lowercase
        
        # 如果什么都没选，默认给小写字母
        if not chars:
            chars = string.ascii_lowercase
            
        result = ''.join(random.choice(chars) for _ in range(length))
        return (result,)
