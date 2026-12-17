"""Check speaker notes of a .pptx against the word budget (135 words per minute).

    python tools/word_budget.py slides.pptx
"""
import sys

from pptx import Presentation

WPM = 135
LIMIT_S = 15 * 60


def main(path: str) -> None:
    total = 0
    for i, slide in enumerate(Presentation(path).slides, 1):
        notes = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
        n = len(notes.split())
        total += n
        print(f"slide {i:2d}: {n:4d} words  ~{n / WPM * 60:5.0f} s")
    secs = total / WPM * 60
    print(f"total {total} words ~ {int(secs // 60)}:{int(secs % 60):02d} at {WPM} wpm "
          f"({'OK' if secs <= LIMIT_S - 20 else 'TOO LONG'}; limit 15:00 with 20 s buffer)")


if __name__ == "__main__":
    main(sys.argv[1])
