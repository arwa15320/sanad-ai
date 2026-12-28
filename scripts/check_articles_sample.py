import json
import re
from pathlib import Path


sample_path = Path("data/processed/articles_sample.jsonl")

expected = {
    1: ("تسري النصوص التشريعية", "وقواعد العدالة."),
    2: ("لا يجوز إلغاء نص تشريعي", "قرر قواعده ذلك التشريع."),
    3: ("تحسب المواعيد بالتقويم الميلادي", "على غير ذلك."),
    4: ("من استعمل حقه استعمالاً مشروعاً", "ينشأ عن ذلك من ضرر."),
    5: ("يكون استعمال الحق غير مشروع", "تحقيقها غير مشروعة."),
    6: ("النصوص المتعلقة بالأهلية تسري", "في تصرفاته السابقة."),
    7: ("تسري النصوص الجديدة المتعلقة بالتقادم", "العمل بالنصوص الجديدة."),
    8: ("إذا قرر النص الجديد مدة التقادم أقصر", "التقادم يتم بانقضاء هذا الباقي."),
    9: ("تسري في شأن الأدلة", "كان ينبغي فيه إعداده."),
    10: ("القانون المصري هو المرجع", "القانون الواجب تطبيقه من بينها."),
    11: ("الحالة المدنية للأشخاص وأهليتهم", "القانون المصري هو الذي يسري."),
    12: ("يرجع في الشروط الموضوعية", "قانون كل من الزوجين."),
    13: ("يسري قانون الدولة التي ينتمي إليها الزوج", "وقت الدعوى."),
    14: ("في الأحوال المنصوص عليها", "فيما عدا شرط الأهلية للزواج."),
    15: ("يسري على الالتزام بالنفقة", "قانون المدين بها."),
    16: ("تسري على المسائل الموضوعية", "قانون الشخص الذي تجب حمايته."),
    17: ("يسري على الميراث والوصية", "المضافة إلى ما بعد الموت."),
    18: ("يسري على الحيازة والملكية", "أو فقدها."),
    19: ("يسري على الالتزامات التعاقدية", "أبرمت في شأن هذا العقار."),
    20: ("العقود ما بين الأحياء", "قانونهما الوطني المشترك."),
}


def normalize(text):
    text = re.sub(r"^\([٠-٩]+[\)(]\s*", "", text)
    text = text.replace("ى", "ي").replace("علي", "على")
    text = text.replace("إلي", "إلى")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


records = [
    json.loads(line)
    for line in sample_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

numbers = [record["article_number"] for record in records]
print("Records:", len(records))
print("Article numbers OK:", numbers == list(range(1, 21)))
print("Duplicates:", len(numbers) - len(set(numbers)))
print()

passed = 0

for record in records:
    number = record["article_number"]
    text = normalize(record["text_ar"])
    expected_start, expected_end = expected[number]

    start_ok = text.startswith(normalize(expected_start))
    end_ok = text.endswith(normalize(expected_end))
    has_english = bool(record["text_en"].strip())
    has_pages = bool(record["pdf_page_start"] and record["pdf_page_end"])

    ok = start_ok and end_ok and has_english and has_pages
    passed += ok

    print(
        number,
        "PASS" if ok else "FAIL",
        "| start:", start_ok,
        "| end:", end_ok,
        "| English:", has_english,
        "| pages:", has_pages,
    )

print()
print(f"Passed: {passed}/20")