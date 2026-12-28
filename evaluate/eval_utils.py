import os
import re

from common.args import args


def caption_images():
    with open(args.object_data_path, encoding="utf-8") as stream:
        used = {line.split(args.column_splitter, 1)[0].strip() for line in stream if line.strip()}
    pattern = r"COCO_train2014_\d{12}\.jpg"
    if not used or any(not re.fullmatch(pattern, name) for name in used):
        raise ValueError("Expected COCO train2014 filenames in objects.txt")
    names = sorted(name for name in os.listdir(args.image_dir_path)
                   if re.fullmatch(pattern, name) and name not in used)
    end = args.default_eval_samples if args.end_pos == int(1e10) else args.end_pos
    if not 0 <= args.start_pos < end <= len(names):
        raise ValueError(f"Invalid evaluation range for {len(names)} eligible COCO images")
    return names[args.start_pos:end]


def get_eval_caption():
    expected = caption_images()
    records = {}
    with open(args.caption_eval_path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            name, sep, caption = line.rstrip("\r\n").replace("### gpt: ", "").partition("###")
            name = name.strip()
            if not sep or not caption.strip() or name in records:
                raise ValueError(f"Invalid or duplicate caption at line {number}")
            # Preserve EFUF's original spacing for character-level BLEU.
            records[name] = caption
    if records.keys() != set(expected):
        raise ValueError("Caption IDs do not match the selected COCO evaluation split")
    return [int(name.removesuffix(".jpg").split("_")[-1]) for name in expected], [records[name] for name in expected]


def choice_correct(response, answer, options):
    text = response.strip()
    match = re.fullmatch(r"(?:answer\s*:\s*)?\(?([a-z])\)?[.!]?", text, re.I)
    if match:
        return match[1].upper() == answer.strip().upper()
    if "match_content" in args.run_name:
        target = options.get(answer.strip().upper())
        return bool(target) and text.casefold() == target.strip().casefold()
    return False
