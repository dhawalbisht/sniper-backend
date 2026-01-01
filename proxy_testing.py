import asyncio
import json
import csv
import re
import random
import time
import datetime
from dotenv import load_dotenv
from browser_use import Agent, Controller
from langchain_google_genai import ChatGoogleGenerativeAI
from tabulate import tabulate
import sys
from pydantic import BaseModel
from typing import List
from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI
from playwright.async_api import async_playwright, Error as PlaywrightError

# Load environment variables
load_dotenv()

# Define output model for leads
class Lead(BaseModel):
    name: str
    website: str
    email: str = ""
    phone: str = ""
    location: str = ""
    services: str = ""
    category: str

class Leads(BaseModel):
    leads: List[Lead]

# Expanded list of user agents for randomization
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.0 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/109.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:102.0) Gecko/20100101 Firefox/102.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/118.0.0.0 Safari/537.36",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.0 Mobile/15E148 Safari/604.1",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Edge/119.0.0.0 Safari/537.36",
]

# Load proxies from proxy.txt (supports ip:port or ip:port:username:password)
def load_proxies(file_path="proxy.txt"):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            proxies = []
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split(":")
                    if len(parts) >= 2:
                        proxy = {"server": f"http://{parts[0]}:{parts[1]}"}
                        if len(parts) == 4:
                            proxy["username"] = parts[2]
                            proxy["password"] = parts[3]
                        proxies.append(proxy)
        return proxies
    except Exception as e:
        print(f"❌ Failed to load proxies: {e}")
        return []

# Test proxy connectivity
async def test_proxy(proxy):
    async with async_playwright() as p:
        try:
            browser = await p.chromium.launch(
                headless=True,
                proxy=proxy,
                timeout=10000  # 10 seconds timeout
            )
            page = await browser.new_page()
            await page.goto("https://www.google.com", timeout=15000)
            await browser.close()
            return True
        except Exception as e:
            print(f"❌ Proxy {proxy['server']} failed: {e}")
            return False

# Initialize controller with output model
controller = Controller(output_model=Leads)

# Initialize LLM for general use
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.7,
    convert_system_message_to_human=True,
)

def generate_dorks_and_save():
    user_input = input(
        "📝 Describe your business needs (e.g., 'I want to find clients in Mumbai looking for interior design services, targeting homeowners and real estate agents'):\n> "
    ).strip()

    extraction_prompt = PromptTemplate(
        input_variables=["user_input"],
        template="""You are an intelligent assistant that extracts structured fields from a business description. Correct typos and normalize short forms (e.g., 'web dev' to 'web development', 'moble dev' to 'mobile development') to ensure accurate, professional terms you may also include terms that you think are relevant to client description.

        Extract the following REQUIRED fields:
        - location (city or region, empty if not specified)
        - services (comma-separated, specific, corrected terms)
        - target_audience (who they want to reach)

        OPTIONAL fields (include if mentioned):
        - company_size
        - budget_indicators

        Input:
        "{user_input}"

        Respond ONLY in strict JSON format with all fields, using empty strings for missing optional fields:
        {{
        "location": "...",
        "services": "...",
        "target_audience": "...",
        "company_size": "",
        "budget_indicators": ""
        }}
        """
    )

    chain_extract = LLMChain(prompt=extraction_prompt, llm=llm)
    result = chain_extract.invoke({"user_input": user_input})

    try:
        raw = result["text"] if isinstance(result, dict) else result
        print("🔎 Extraction Output:\n", raw)

        cleaned = re.sub(r"```(?:json)?\s*", "", raw)
        cleaned = re.sub(r"\s*```", "", cleaned).strip()

        parsed = json.loads(cleaned)
    except Exception as e:
        print(f"❌ Failed to extract structured details: {e}")
        return

    location = parsed["location"].strip().lower().replace(" ", "_")
    services = parsed["services"].strip()
    target_audience = parsed["target_audience"].strip()

    json_key = f"{location}_{services.replace(' ', '_')}_clients"

    llm_dork = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )

    dork_prompt = PromptTemplate(
        input_variables=["services", "location", "target_audience"],
        template="""You are an expert in OSINT and Google search techniques for B2B lead generation. Use the provided parameters to create targeted Google Dork queries.

        ### Input Parameters:
        - Industry/Services: {services}
        - Geographic Location: {location}
        - Target Client Profile: {target_audience}
        - Company Size: {company_size}
        - Budget Indicators: {budget_indicators}

        ### Required Output:
        Generate 25 precise Google Dork queries combining:
        1. Platform Targeting: linkedin.com, clutch.co, manta.com, yellowpages.com, indiamart.com, .gov, etc.
        2. Contact Information: "email", "phone", "contact number"
        3. Intent Signals: "looking for", "seeking", "RFP", "contract opportunity"
        4. Advanced Operators: site:, inurl:, intitle:, intext:, filetype:

        ### Quality Requirements:
        - Executable in Google Search
        - Prioritize contact information
        - Include 5 document leak queries (PDFs, spreadsheets)
        - 3 LinkedIn queries, 2 government tenders, 2 job postings
        - Max 120 characters per query

        ### Formatting:
        - One query per line
        - No numbering or explanations

        Now generate 25 superior quality dork queries:
        """
    )

    chain_dork = LLMChain(prompt=dork_prompt, llm=llm_dork)
    result = chain_dork.invoke({
        "services": services,
        "location": location.replace("_", " "),
        "target_audience": target_audience,
        "company_size": "",
        "budget_indicators": ""
    })

    dorks_text = result.get("text", result) if isinstance(result, dict) else result
    dork_list = [line.lstrip("-• ").strip() for line in dorks_text.strip().split("\n") if line.strip()]

    output_dict = {
        "created_at": datetime.datetime.now().isoformat(),
        "dorks": {
            json_key: dork_list
        }
    }

    import os
    os.makedirs("output", exist_ok=True)
    filepath = "output/generated_dorks.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(output_dict, f, indent=2)

    print(f"\n✅ Dorks saved with timestamp in {filepath}\n")
    for i, dork in enumerate(dork_list, 1):
        print(f"{i:02d}. {dork}")

# Task template for scraping
task_template = """
Your objective is to comprehensively scrape company leads for the {category} industry using:
{dork}

INSTRUCTIONS:
1. Perform Google search using the provided dork
2. If CAPTCHA appears try to solve it :
   - Describe it in detail
   - Note the URL where it appeared
   - Skip this dork entirely (don't proceed to next pages)
3. Extraction process:(don't visit those links just extract from available data)
   a. On the current page:
      - Extract ALL available leads without skipping any
      - Continue scraping until no more leads are detectable on the page
   b. Only after completely scraping current page till end:
      - Move to next page if available (max 2 pages total)
      - Repeat the exhaustive extraction process
4. For each result extract these details (if available):
   - Company name (from title, snippet, or visible text)
   - Website URL (primary link from result or alternative profile links)
   - All visible contact information:
     * Email addresses
     * Phone numbers
   - Physical location (any address or geographic reference)
   - Services/products offered (inferred from context)
   - Category: "{category}" (as provided)
   - Page number where lead was found (1 or 2)

DATA QUALITY REQUIREMENTS:
- Extract ALL available data points from each lead
- Never skip a lead unless it's completely empty/no data
- Include partial leads (mark missing fields as "N/A")
- For contacts: extract ALL found emails/phones, not just first one
- Verify URLs are clickable/complete

OUTPUT FORMAT:
Return structured JSON with:
- "search_dork": the dork used
- "category": the provided category
- "page_count": number of pages scraped (0 if CAPTCHA)
- "leads": array of all found leads
- "captcha_encountered": boolean (true if blocked)
- "captcha_details": description if encountered

Return ALL valid data, prioritizing completeness over perfection. Only skip if CAPTCHA appears.
"""

def normalize_lead(lead_data: dict, category: str) -> Lead:
    return Lead(
        name=lead_data.get("name", "") or lead_data.get("company_name", "") or "",
        website=lead_data.get("website", "") or lead_data.get("url", "") or "",
        email=lead_data.get("email", "") or "",
        phone=lead_data.get("phone", "") or lead_data.get("contact_number", "") or "",
        location=lead_data.get("location", "") or "",
        services=", ".join(lead_data.get("services", [])) if isinstance(lead_data.get("services"), list) else lead_data.get("services", ""),
        category=category
    )

async def process_dork(category: str, dork: str, is_first_dork: bool, max_retries: int = 3) -> List[Lead]:
    proxies = load_proxies()
    if not proxies:
        print("⚠️ No proxies available, proceeding without proxy.")
    attempt = 0

    while attempt < max_retries:
        proxy = random.choice(proxies) if proxies else None
        if proxy:
            print(f"Attempt {attempt + 1}/{max_retries} - Using proxy: {proxy['server']}")
            if not await test_proxy(proxy):
                print(f"❌ Proxy {proxy['server']} is invalid, trying another.")
                proxies.remove(proxy)  # Remove invalid proxy
                attempt += 1
                continue

        user_agent = random.choice(USER_AGENTS)
        print(f"Using user agent: {user_agent}")

        async with async_playwright() as p:
            try:
                browser = await p.chromium.launch(
                    headless=True,
                    proxy=proxy,
                    timeout=10000
                )
                context = await browser.new_context(
                    user_agent=user_agent,
                    viewport={"width": random.randint(1280, 1920), "height": random.randint(720, 1080)}
                )
                page = await context.new_page()

                # Simulate human-like behavior
                await page.goto("https://www.google.com", timeout=15000)
                await page.wait_for_timeout(random.randint(1000, 3000))  # Random delay
                await page.mouse.move(random.randint(100, 500), random.randint(100, 500))  # Random mouse movement

                task = task_template.format(category=category, dork=dork)
                agent = Agent(task=task, llm=llm, controller=controller, use_vision=False)
                try:
                    history = await agent.run()
                    if any("captcha" in str(e).lower() for e in history.errors()):
                        print(f"⚠️ CAPTCHA encountered for {category} - {dork}")
                        attempt += 1
                        if attempt < max_retries:
                            print(f"Retrying with a new proxy and user agent...")
                            await asyncio.sleep(random.randint(5, 15))
                            continue
                        return []
                    leads = extract_leads_from_history(history, category)
                    result = history.final_result()
                    if result:
                        try:
                            parsed = Leads.model_validate_json(result)
                            leads.extend([normalize_lead(lead.dict(), category) for lead in parsed.leads])
                        except Exception as e:
                            print(f"⚠️ Failed to parse final result for {category} - {dork}: {e}")
                    return leads
                except PlaywrightError as e:
                    print(f"❌ Playwright error for {category} - {dork}: {e}")
                    attempt += 1
                    if attempt < max_retries:
                        print(f"Retrying with a new proxy and user agent...")
                        await asyncio.sleep(random.randint(5, 15))
                        continue
                    return []
                finally:
                    await context.close()
                    await browser.close()
            except Exception as e:
                print(f"❌ Error processing {category} - {dork}: {e}")
                attempt += 1
                if attempt < max_retries:
                    print(f"Retrying with a new proxy and user agent...")
                    await asyncio.sleep(random.randint(5, 15))
                    continue
                return []

def extract_leads_from_history(history, category: str) -> List[Lead]:
    leads = []
    for content in history.extracted_content():
        print(f"Extracted content: {content}")  # Debug
        try:
            data = json.loads(content)
            if isinstance(data, dict) and "leads" in data:
                for item in data.get("leads", []):
                    leads.append(normalize_lead(item, category))
            elif isinstance(data, dict):
                leads.append(normalize_lead(data, category))
            elif isinstance(data, list):
                for item in data:
                    leads.append(normalize_lead(item, category))
        except json.JSONDecodeError:
            continue
    print(f"Total leads extracted from history: {len(leads)}")  # Debug
    return leads

def save_leads(leads: List[Lead], filename: str = 'leads.csv', is_first_write: bool = False):
    try:
        mode = 'w' if is_first_write else 'a'
        with open(filename, mode, newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=Lead.__fields__.keys())
            if is_first_write:
                writer.writeheader()
            writer.writerows([lead.dict() for lead in leads])
        print(f"✅ Saved {len(leads)} leads to {filename}")
    except Exception as e:
        print(f"❌ Failed to save leads: {e}")

async def main():
    generate_dorks_and_save()
    with open('output/generated_dorks.json', 'r', encoding='utf-8') as file:
        dorks_file_data = json.load(file)
    print(f"Dorks file created at: {dorks_file_data.get('created_at', 'Unknown')}")
    dorks_data = dorks_file_data.get("dorks", {})
    all_dorks = [(category, dork) for category, dorks in dorks_data.items() for dork in dorks]
    random.shuffle(all_dorks)
    all_leads = []
    is_first_dork = True
    for category, dork in all_dorks:
        print(f"\nProcessing: {category} - {dork}")
        sys.stdout.flush()
        leads = await process_dork(category, dork, is_first_dork)
        print(f"Leads found: {len(leads)}")  # Debug
        if leads:
            save_leads(leads, is_first_write=is_first_dork)
            all_leads.extend(leads)
            is_first_dork = False
        delay = random.randint(15, 45)  # Increased delay to reduce detection
        print(f"Waiting {delay}s... (Total leads: {len(all_leads)})")
        await asyncio.sleep(delay)
        if len(all_leads) >= 1000:
            break
    if all_leads:
        print("\nSummary:")
        print(f"Total leads collected: {len(all_leads)}")
        print(f"Unique categories: {len(set(lead.category for lead in all_leads))}")
        print("\nSample leads:")
        for lead in random.sample(all_leads, min(5, len(all_leads))):
            print(f"{lead.category}: {lead.name} - {lead.website}")
    else:
        print("No leads collected")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        print(f"Fatal error: {e}")
        sys.exit(1)