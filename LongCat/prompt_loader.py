def load_prompt_or_image(prompt_source, prompt_idx, prompt, image_path=None):
    """Load the prompt (and optional image path) for the requested source.

    Categories:
    - direct_prompt: Use the directly provided prompt string.
    - text_to_video_from_file: Load non-empty lines from a ``.txt`` file (0-based ``prompt_idx``).
    """
    if prompt_source == "direct_prompt":
        if prompt_idx != 0:
            raise ValueError(f"direct_prompt expects prompt_idx=0, got {prompt_idx}")
        return prompt, image_path

    if prompt_source == "text_to_video_from_file":
        if not str(prompt).endswith(".txt"):
            raise ValueError(f"Prompt file must end with .txt, got: {prompt}")
        with open(prompt, "r", encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]
        if not (0 <= prompt_idx < len(prompts)):
            raise IndexError(
                f"prompt_idx={prompt_idx} out of range for {len(prompts)} prompts in {prompt}"
            )
        return prompts[prompt_idx], image_path

    raise ValueError(f"Invalid prompt source: {prompt_source}")
