import subprocess, re, os
UP = "/mnt/user-data/uploads/"
FILES = {
 "D01":"NHS_salt_page.pdf","D02":"NHS_sugar_page.pdf","D03":"UK_SACN_Why_5__explainer.pdf",
 "D04":"US_Dietary_Guidelines_2025-2030.pdf","D05":"USDA_fact_sheet_on_the_new_guidelines.pdf",
 "D06":"WHO_sodium_reduction_fact_sheet.pdf","D07":"WHO_sugars_guideline_news_release__2015_.pdf",
 "D08":"Dietary_Guidelines_2020-2025_ExecutiveSummary.pdf",
 "D09":"How_to_Stay_in_the_Sodium_Safe_Zone___Harvard_Health.pdf",
 "D10":"AHA_sodium_page.pdf","D11":"ASEM_2019_DRI_sodium_potassium_Summary.pdf",
 "D12":"AHA_presidential_advisory_press_release_EurekAlert.pdf"}
def norm(t):
    t = t.replace("\u2019","'").replace("\u2018","'").replace("\u201c",'"').replace("\u201d",'"')
    t = t.replace("\u2013","-").replace("\u2014","-").replace("\u00a0"," ").replace("\u2011","-")
    t = re.sub(r"-\s*\n\s*", "-", t)       # hyphenated line breaks
    return re.sub(r"\s+"," ",t)
def load():
    pages = {}
    for d,f in FILES.items():
        txt = subprocess.run(["pdftotext",UP+f,"-"],capture_output=True,text=True).stdout
        pages[d] = [norm(p) for p in txt.split("\f")]
    return pages
