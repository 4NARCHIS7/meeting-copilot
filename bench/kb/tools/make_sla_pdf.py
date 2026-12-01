"""Regenerate bench/kb/docs/sla_policy.pdf, the two-page PDF of the evaluation corpus.

Run on macOS (uses the system PT Sans font, SIL Open Font License, which has Cyrillic):

    uv run --with reportlab python bench/kb/tools/make_sla_pdf.py

reportlab is needed only here, so it is not a project dependency.
"""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

FONT = "/System/Library/Fonts/Supplemental/PTSans.ttc"
OUT = Path(__file__).resolve().parents[1] / "docs" / "sla_policy.pdf"

PAGES = [
    (
        "Политика уровня обслуживания (SLA)",
        [
            "Документ описывает гарантии доступности публичного API и порядок компенсаций.",
            "Стандартный тариф: доступность API не ниже 99,5 процента в календарный месяц. "
            "Премиальный тариф: не ниже 99,9 процента, доступен только после успешного "
            "нагрузочного тестирования под профиль клиента.",
            "Плановые работы не учитываются в простое, если клиент предупреждён минимум "
            "за 48 часов.",
        ],
    ),
    (
        "Реагирование на инциденты и компенсации",
        [
            "Инцидент первого приоритета (P1, сервис недоступен для всех клиентов): время "
            "реакции 15 минут, круглосуточно. Инцидент второго приоритета (P2, деградация "
            "для части клиентов): время реакции 1 час в рабочее время.",
            "Если доступность за месяц оказалась ниже обещанной, клиент получает кредит "
            "10 процентов от месячной стоимости за каждые полпроцента недоступности, "
            "но не больше 50 процентов.",
        ],
    ),
]


def main() -> None:
    pdfmetrics.registerFont(TTFont("PTSans", FONT, subfontIndex=0))
    title = ParagraphStyle("title", fontName="PTSans", fontSize=16, leading=20, spaceAfter=12)
    body = ParagraphStyle("body", fontName="PTSans", fontSize=11, leading=15, spaceAfter=8)
    story = []
    for i, (heading, paragraphs) in enumerate(PAGES):
        if i:
            story.append(PageBreak())
        story.append(Paragraph(heading, title))
        story.append(Spacer(1, 6))
        story += [Paragraph(p, body) for p in paragraphs]
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, title="SLA policy", author="Meeting Copilot")
    doc.build(story)
    print(OUT)


if __name__ == "__main__":
    main()
