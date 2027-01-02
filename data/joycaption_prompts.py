"""The questions JoyCaption Beta One understands, as its authors list them (github.com/fpgaminer/joycaption, "How to Prompt JoyCaption")."""

from __future__ import annotations

from collections.abc import Iterable

CUSTOM = "custom"
ANY_LENGTH = "any"
NAMED_LENGTHS = ("very short", "short", "medium-length", "long", "very long")
LENGTHS = (ANY_LENGTH, *NAMED_LENGTHS, *(f"{n} words" for n in range(20, 270, 10)))

_STRAIGHT = ("Begin with the main subject and medium. Mention pivotal elements\u2014people, objects, scenery\u2014using confident, definite language. "
             "Focus on concrete details like color, shape, texture, and spatial relationships. Show how elements interact. Omit mood and speculative "
             "wording. If text is present, quote it exactly. Note any watermarks, signatures, or compression artifacts. Never mention what's absent, "
             "resolution, or unobservable details. Vary your sentence structure and keep the description concise, without starting with "
             "\u201cThis image is\u2026\u201d or similar phrasing.")
_DANBOORU = ("Generate only comma-separated Danbooru tags (lowercase_underscores). Strict order: `artist:`, `copyright:`, `character:`, `meta:`, then "
             "general tags. Include counts (1girl), appearance, clothing, accessories, pose, expression, actions, background. Use precise Danbooru "
             "syntax. No extra text.")
_E621 = ("comma-separated list of e621 tags in alphabetical order for this image. Start with the artist, copyright, character, species, meta, and lore "
         "tags (if any), prefixed by 'artist:', 'copyright:', 'character:', 'species:', 'meta:', and 'lore:'. Then all the general tags.")
_RULE34 = ("comma-separated list of rule34 tags in alphabetical order for this image. Start with the artist, copyright, character, and meta tags (if any), "
           "prefixed by 'artist:', 'copyright:', 'character:', and 'meta:'. Then all the general tags.")
_CRITIC = ("Analyze this image like an art critic would with information about its composition, style, symbolism, the use of color, light, any artistic "
           "movement it might belong to, etc.")

# mode -> (any length, a number of words, a named length)
MODES = {
    "descriptive": ("Write a detailed description for this image.", "Write a detailed description for this image in {words} words or less.",
                    "Write a {length} detailed description for this image."),
    "descriptive casual": ("Write a descriptive caption for this image in a casual tone.",
                           "Write a descriptive caption for this image in a casual tone within {words} words.",
                           "Write a {length} descriptive caption for this image in a casual tone."),
    "straightforward": (f"Write a straightforward caption for this image. {_STRAIGHT}",
                        f"Write a straightforward caption for this image within {{words}} words. {_STRAIGHT}",
                        f"Write a {{length}} straightforward caption for this image. {_STRAIGHT}"),
    "stable diffusion prompt": ("Output a stable diffusion prompt that is indistinguishable from a real stable diffusion prompt.",
                                "Output a stable diffusion prompt that is indistinguishable from a real stable diffusion prompt. {words} words or less.",
                                "Output a {length} stable diffusion prompt that is indistinguishable from a real stable diffusion prompt."),
    "midjourney prompt": ("Write a MidJourney prompt for this image.", "Write a MidJourney prompt for this image within {words} words.",
                          "Write a {length} MidJourney prompt for this image."),
    "danbooru tags": (_DANBOORU, f"{_DANBOORU} {{words}} words or less.", f"{_DANBOORU} {{length}} length."),
    "e621 tags": (f"Write a {_E621}", f"Write a {_E621} Keep it under {{words}} words.", f"Write a {{length}} {_E621}"),
    "rule34 tags": (f"Write a {_RULE34}", f"Write a {_RULE34} Keep it under {{words}} words.", f"Write a {{length}} {_RULE34}"),
    "booru-like tags": ("Write a list of Booru-like tags for this image.", "Write a list of Booru-like tags for this image within {words} words.",
                        "Write a {length} list of Booru-like tags for this image."),
    "art critic": (_CRITIC, f"{_CRITIC} Keep it within {{words}} words.", f"{_CRITIC} Keep it {{length}}."),
    "product listing": ("Write a caption for this image as though it were a product listing.",
                        "Write a caption for this image as though it were a product listing. Keep it under {words} words.",
                        "Write a {length} caption for this image as though it were a product listing."),
    "social media post": ("Write a caption for this image as if it were being used for a social media post.",
                          "Write a caption for this image as if it were being used for a social media post. Limit the caption to {words} words.",
                          "Write a {length} caption for this image as if it were being used for a social media post."),
}
TAG_MODES = frozenset({"danbooru tags", "e621 tags", "rule34 tags", "booru-like tags"})

# short name (one word, so a list of them is text with spaces between) -> the sentence appended to the question
EXTRAS = {
    "changeable_traits_only": "Do NOT include information about people/characters that cannot be changed (like ethnicity, gender, etc), but do still "
                              "include changeable attributes (like hair style).",
    "lighting": "Include information about lighting.",
    "camera_angle": "Include information about camera angle.",
    "watermark_yes_or_no": "Include information about whether there is a watermark or not.",
    "jpeg_artifacts": "Include information about whether there are JPEG artifacts or not.",
    "camera_settings": "If it is a photo you MUST include information about what camera was likely used and details such as aperture, shutter speed, ISO, etc.",
    "keep_it_PG": "Do NOT include anything sexual; keep it PG.",
    "no_resolution": "Do NOT mention the image's resolution.",
    "aesthetic_quality": "You MUST include information about the subjective aesthetic quality of the image from low to very high.",
    "composition": "Include information on the image's composition style, such as leading lines, rule of thirds, or symmetry.",
    "no_text": "Do NOT mention any text that is in the image.",
    "depth_of_field": "Specify the depth of field and whether the background is in focus or blurred.",
    "light_sources": "If applicable, mention the likely use of artificial or natural lighting sources.",
    "no_ambiguity": "Do NOT use any ambiguous language.",
    "sfw_rating": "Include whether the image is sfw, suggestive, or nsfw.",
    "important_only": "ONLY describe the most important elements of the image.",
    "no_artist_or_title": "If it is a work of art, do not include the artist's name or the title of the work.",
    "orientation": "Identify the image orientation (portrait, landscape, or square) and aspect ratio if obvious.",
    "vulgar_slang": "Use vulgar slang and profanity, such as (but not limited to) \"fucking,\" \"slut,\" \"cock,\" etc.",
    "blunt_wording": "Do NOT use polite euphemisms\u2014lean into blunt, casual phrasing.",
    "ages": "Include information about the ages of any people/characters when applicable.",
    "shot_size": "Mention whether the image depicts an extreme close-up, close-up, medium close-up, medium shot, cowboy shot, medium wide shot, wide "
                 "shot, or extreme wide shot.",
    "no_mood": "Do not mention the mood/feeling/etc of the image.",
    "vantage_height": "Explicitly specify the vantage height (eye-level, low-angle worm\u2019s-eye, bird\u2019s-eye, drone, rooftop, etc.).",
    "mention_watermark": "If there is a watermark, you must mention it.",
    "no_meta_phrases": "Your response will be used by a text-to-image model, so avoid useless meta phrases like \u201cThis image shows\u2026\u201d, "
                       "\"You are looking at...\", etc.",
}
_NAME = "If there is a person/character in the image you must refer to them as {name}."


def build_prompt(mode: str = "descriptive", length: str = "long", extras: Iterable[str] = (), name: str = "", custom: str = "") -> str:
    """The question for one run. ``custom`` mode asks ``custom`` as written; the other modes add ``name`` and ``extras`` to their question."""
    if mode == CUSTOM:
        if not custom.strip():
            raise ValueError("the mode is 'custom' but the custom prompt is empty")
        return custom.strip()
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {', '.join((*MODES, CUSTOM))}")
    if length not in LENGTHS:
        raise ValueError(f"unknown length {length!r}; choose from {', '.join(LENGTHS)}")
    unknown = sorted(set(extras) - set(EXTRAS))
    if unknown:
        raise ValueError(f"unknown extra instructions: {', '.join(unknown)}")
    anything, counted, named = MODES[mode]
    if length == ANY_LENGTH:
        question = anything
    elif length in NAMED_LENGTHS:
        question = named.format(length=length)
    else:
        question = counted.format(words=length.removesuffix(" words"))
    parts = [question, *([_NAME.format(name=name.strip())] if name.strip() else []), *(EXTRAS[key] for key in EXTRAS if key in set(extras))]
    return " ".join(parts)
