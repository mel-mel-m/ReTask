"""기존 작업명과 관련 새 작업명을 함께 추천 순서로 정렬한다."""

from difflib import SequenceMatcher
import re
import unicodedata


KEYWORDS = {
    "coding": "코딩 코드 프로그래밍 개발 디버깅 python vscode programming",
    "homework": "숙제 과제 문제풀이 학교 공부 assignment school study",
    "entertainment": "게임 영상 유튜브 음악 영화 game video youtube music",
    "communication": "메시지 대화 채팅 회의 메일 chat meeting email",
    "web_browsing": "웹 인터넷 검색 뉴스 사이트 search browsing website",
    "reading": "읽기 독서 책 기사 문서 read book article",
    "writing": "글쓰기 작문 보고서 문서 작성 essay report word",
    "research": "연구 가설 실험 연구노트 논문 탐구 문헌 검토 hypothesis experiment literature research",
    "design": "디자인 그림 일러스트 편집 figma photoshop illustration",
    "presentation": "발표 슬라이드 프레젠테이션 ppt powerpoint slides",
    "data_analysis": "데이터 분석 통계 스프레드시트 excel spreadsheet statistics",
    "video_editing": "영상 편집 동영상 프리미어 캡컷 premiere capcut",
}


def key(value):
    text = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[\W_]+", "", text)


ALIASES = {
    key(label): [key(word) for word in words.split()]
    for label, words in KEYWORDS.items()
}


def suggest_labels(query, known, limit=6):
    needle = key(query)
    existing = {key(label): label for label in sorted(known) if key(label)}
    candidates = {key(label): label for label in KEYWORDS}
    candidates.update(existing)
    ranked = []
    for normalized, label in candidates.items():
        terms = [normalized, *ALIASES.get(normalized, [])]
        if not needle:
            if normalized in existing:
                ranked.append((0, label))
            continue
        score = max(
            1.0
            if needle == term
            else 0.85
            if term.startswith(needle)
            else 0.72
            if needle in term or (len(term) >= 2 and term in needle)
            else 0.65 * SequenceMatcher(None, needle, term).ratio()
            for term in terms
        )
        if score >= 0.48:
            ranked.append((score + (0.16 if normalized in existing else 0), label))
    return [
        label for _, label in sorted(ranked, key=lambda row: (-row[0], row[1]))[:limit]
    ]
