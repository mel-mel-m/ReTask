"""기존 단일 레이블도 읽고 레이블 집합을 표준 JSON 배열로 저장한다."""

import json
import re

EMPTY_VALUES = {"", "nan", "none", "null", "nat", "<na>", "미지정", "unspecified", "-"}


def parse_labels(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        items = value
    else:
        text = str(value).strip()
        if text.casefold() in EMPTY_VALUES:
            return []
        if text.startswith("["):
            items = json.loads(text)
            if not isinstance(items, list):
                raise ValueError("레이블은 문자열 목록이어야 합니다.")
        else:
            items = re.split(r"[,;|]", text)
    if any(not isinstance(item, str) for item in items):
        raise ValueError("레이블 목록에는 문자열만 넣으세요.")
    return sorted(
        {item.strip() for item in items if item.strip().casefold() not in EMPTY_VALUES}
    )


def dump_labels(value):
    return json.dumps(parse_labels(value), ensure_ascii=False)


def normalized_labels(value):
    labels = parse_labels(value)
    return dump_labels(labels) if labels else ""


def display_labels(value):
    return ", ".join(parse_labels(value))


def label_vocabulary(values):
    return sorted({label for value in values for label in parse_labels(value)})
