from selenium import webdriver
from selenium.webdriver.common.by import By
import pandas as pd
import time

def scrape_jobs():
    driver = webdriver.Chrome()
    all_jobs = []

    for page in range(1, 6):
        if page == 1:
            url = "https://www.naukri.com/data-scientist-jobs"
        else:
            url = f"https://www.naukri.com/data-scientist-jobs-{page}"

        driver.get(url)
        time.sleep(5)

        job_cards = driver.find_elements(By.CLASS_NAME, "cust-job-tuple")

        for card in job_cards:
            try:
                title = card.find_element(By.CLASS_NAME, "title").text
            except:
                title = ""

            try:
                company = card.find_element(By.CLASS_NAME, "comp-name").text
            except:
                company = ""

            try:
                experience = card.find_element(By.CLASS_NAME, "expwdth").text
            except:
                experience = ""

            try:
                location = card.find_element(By.CLASS_NAME, "locWdth").text
            except:
                location = ""
            
            try:
                skill_elements = card.find_elements(By.CLASS_NAME, "tag-li")
                skills = [skill.text for skill in skill_elements]
                skills = ", ".join(skills)
            except:
                 skills = ""
            
            
            all_jobs.append({
                "Title": title,
                "Company": company,
                "Experience": experience,
                "Location": location,
                "Skills": skills
            })

        print(f"Page {page} scraped")

    driver.quit()

    df = pd.DataFrame(all_jobs)
    df.drop_duplicates(inplace=True)
    df.to_csv("data/raw_jobs.csv", index=False)

    print("All Pages Scraped Successfully 🚀")

if __name__ == "__main__":
    scrape_jobs()