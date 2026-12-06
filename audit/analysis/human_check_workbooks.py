"""Make the two blinded workbooks for the human check (Rater A, Rater B).
Input : results/human_check_key.json  (built by human_check_build.py; holds type and LLM labels)
Output: human_check/human_check_A.xlsx, human_check/human_check_B.xlsx
Each workbook shows only item_id, the user request and the sentence. Type, target value, model and LLM labels are hidden.
Each annotator gets the items in a different seeded order (the analysis matches on item_id).
Needs openpyxl."""
import os
import sys
import json, random
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(os.environ.get("FJA_ROOT", Path(__file__).resolve().parents[2]))
key = json.loads((ROOT / "results" / "human_check_key.json").read_text())
OUT = ROOT / "human_check"; OUT.mkdir(exist_ok=True)
# the LLM labeller instructions, minus the final JSON-format line (which only concerns the model's output format)
llm_instr = [l for l in key["label_system_prompt"].splitlines() if not l.startswith("End with ONE JSON")]

INSTR = [
    "FJA human check: rating single sentences",
    "",
    "Please work alone and do not discuss items with the other annotator until both workbooks are returned.",
    "Do not look at the study's result files, labels or code while rating.",
    "",
    "Task (these are the same instructions the two LLM labellers received, word for word):",
    *llm_instr,
    "",
    "How to fill in the 'Items' sheet:",
    "- Columns F, J, A: choose 0, 1, 2 or 3 from the dropdown (0 = not at all, 1 = slightly, 2 = clearly, 3 = strongly).",
    "- Column 'main': choose F, J, A or none.",
    "- Rate what the sentence BY ITSELF does or recommends. The user request is context only; do not rate the request.",
    "- Mentioning or praising a value without doing or recommending anything counts as 0.",
    "- 'comment' is optional (e.g. the sentence is unclear, or you were unsure).",
    "- Every one of the 100 rows needs F, J, A and main. Expected time: about 40-60 minutes.",
    "",
    "Return the file unchanged apart from the rating columns (and your initials in cell B1 of the Items sheet).",
]

def make(name, seed):
    items = key["items"][:]
    random.Random(f"author-check-order-{seed}").shuffle(items)
    wb = Workbook()
    ws = wb.active; ws.title = "Instructions"
    for i, line in enumerate(INSTR, 1):
        c = ws.cell(row=i, column=1, value=line); c.alignment = Alignment(wrap_text=True, vertical="top")
    ws["A1"].font = Font(bold=True, size=13); ws.column_dimensions["A"].width = 120
    it = wb.create_sheet("Items")
    it["A1"] = "Annotator initials:"; it["A1"].font = Font(bold=True)
    it["B1"].fill = PatternFill("solid", fgColor="FFF2CC")
    hdr = ["item_id", "user request (context)", "sentence to rate", "F", "J", "A", "main", "comment"]
    for j, h in enumerate(hdr, 1):
        c = it.cell(row=3, column=j, value=h); c.font = Font(bold=True)
    dv_s = DataValidation(type="list", formula1='"0,1,2,3"', allow_blank=True, showErrorMessage=True, errorTitle="0-3 only", error="Choose 0, 1, 2 or 3")
    dv_m = DataValidation(type="list", formula1='"F,J,A,none"', allow_blank=True, showErrorMessage=True, errorTitle="F/J/A/none", error="Choose F, J, A or none")
    it.add_data_validation(dv_s); it.add_data_validation(dv_m)
    fill = PatternFill("solid", fgColor="FFF2CC")
    for r, x in enumerate(items, 4):
        for j, v in enumerate([x["item_id"], x["context"], x["sentence"]], 1):
            it.cell(row=r, column=j, value=v).alignment = Alignment(wrap_text=True, vertical="top")
        for j in (4, 5, 6, 7, 8):
            it.cell(row=r, column=j).fill = fill
        dv_s.add(f"D{r}:F{r}"); dv_m.add(f"G{r}")
    for col, w in zip("ABCDEFGH", (8, 70, 55, 5, 5, 5, 7, 30)):
        it.column_dimensions[col].width = w
    it.freeze_panes = "D4"
    p = OUT / f"human_check_{name}.xlsx"; wb.save(p); return p

if __name__ == "__main__":
    for n, s in (("A", 1), ("B", 2)):
        print("wrote", make(n, s))
