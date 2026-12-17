import comfy.sd
import comfy.utils
import folder_paths


class LoadDiffutionModelAndLoras:
    @classmethod
    def INPUT_TYPES(cls):
        diffusion_models = folder_paths.get_filename_list("diffusion_models")
        lora_choices = ["None"] + folder_paths.get_filename_list("loras")

        inputs = {
            "required": {
                "unet_name": (diffusion_models,),
            }
        }

        for i in range(1, 4):
            inputs["required"][f"lora_name_{i}"] = (lora_choices,)
            inputs["required"][f"strength_model_{i}"] = (
                "FLOAT",
                {
                    "default": 1.0,
                    "min": -10.0,
                    "max": 10.0,
                    "step": 0.05,
                },
            )

        return inputs

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_and_apply"
    CATEGORY = "loaders/custom"

    def load_and_apply(
        self,
        unet_name,
        lora_name_1,
        strength_model_1,
        lora_name_2,
        strength_model_2,
        lora_name_3,
        strength_model_3,
    ):
        diffusion_path = folder_paths.get_full_path_or_raise(
            "diffusion_models", unet_name
        )
        model = comfy.sd.load_diffusion_model(diffusion_path)

        lora_slots = [
            (lora_name_1, strength_model_1),
            (lora_name_2, strength_model_2),
            (lora_name_3, strength_model_3),
        ]

        loaded_lora_cache = {}

        for lora_name, strength in lora_slots:
            if not lora_name or lora_name == "None" or strength == 0:
                continue

            if lora_name not in loaded_lora_cache:
                lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
                loaded_lora_cache[lora_name] = comfy.utils.load_torch_file(
                    lora_path, safe_load=True
                )

            lora_weights = loaded_lora_cache[lora_name]
            model, _ = comfy.sd.load_lora_for_models(
                model, None, lora_weights, strength, 0.0
            )

        return (model,)