import asyncio
import json
import csv
import re
import random
import time
from dotenv import load_dotenv
from browser_use import Agent, Controller
from langchain_google_genai import ChatGoogleGenerativeAI
from tabulate import tabulate
import sys
from pydantic import BaseModel
from typing import List
from langchain_openai import ChatOpenAI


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

# Initialize controller with output model
controller = Controller(output_model=Leads)

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

# Load Google dorks from JSON file
with open('google_dorks.json', 'r') as file:
    dorks_data = json.load(file)

# Combine and randomize dorks
all_dorks = [(category, dork) for category, dorks in dorks_data.items() for dork in dorks]
random.shuffle(all_dorks)

# Task template with CAPTCHA handling instructions
task_template = """
Your objective is to comprehensively scrape company leads for the {category} industry using:
{dork}

INSTRUCTIONS:
1. Perform Google search using the provided dork
2. If CAPTCHA appears:
   - Describe it in detail
   - Note the URL where it appeared
   - Skip this dork entirely (don't proceed to next pages)
3. Extraction process:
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
    """Normalize lead data into our model"""
    return Lead(
        name=lead_data.get("name", "") or lead_data.get("company_name", "") or "",
        website=lead_data.get("website", "") or lead_data.get("url", "") or "",
        email=lead_data.get("email", "") or "",
        phone=lead_data.get("phone", "") or lead_data.get("contact_number", "") or "",
        location=lead_data.get("location", "") or "",
        services=", ".join(lead_data.get("services", [])) if isinstance(lead_data.get("services"), list) else lead_data.get("services", ""),
        category=category
    )

async def process_dork(category: str, dork: str, is_first_dork: bool) -> List[Lead]:
    """Process a single dork with enhanced error handling"""
    task = task_template.format(category=category, dork=dork)
    agent = Agent(task=task, llm=llm, controller=controller, use_vision=False)
    
    try:
        history = await agent.run()
        
        # Check for CAPTCHAs in history
        if any("captcha" in str(e).lower() for e in history.errors()):
            print(f"⚠️ CAPTCHA encountered for {category} - {dork}")
            return []
        
        result = history.final_result()
        if not result:
            print(f"⚠️ No results for {category} - {dork}")
            return []
        
        try:
            parsed = Leads.model_validate_json(result)
            return [normalize_lead(lead.dict(), category) for lead in parsed.leads]
        except Exception as e:
            print(f"⚠️ Failed to parse results for {category} - {dork}: {e}")
            # Fallback to log extraction
            return extract_leads_from_history(history, category)
            
    except Exception as e:
        print(f"❌ Error processing {category} - {dork}: {e}")
        return []

def extract_leads_from_history(history, category: str) -> List[Lead]:
    """Fallback extraction from history logs"""
    leads = []
    for content in history.extracted_content():
        try:
            data = json.loads(content)
            if isinstance(data, list):
                for item in data:
                    leads.append(normalize_lead(item, category))
            elif isinstance(data, dict):
                leads.append(normalize_lead(data, category))
        except json.JSONDecodeError:
            continue
    return leads

def save_leads(leads: List[Lead], filename: str = 'leads.csv', is_first_write: bool = False):
    """Save leads to CSV with proper error handling"""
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
    all_leads = []
    is_first_dork = True
    
    for category, dork in all_dorks:
        print(f"\nProcessing: {category} - {dork}")
        sys.stdout.flush()
        
        leads = await process_dork(category, dork, is_first_dork)
        if leads:
            save_leads(leads, is_first_write=is_first_dork)
            all_leads.extend(leads)
            is_first_dork = False
        
        # Randomized delay with progress update
        delay = random.randint(10, 30)
        print(f"Waiting {delay}s... (Total leads: {len(all_leads)})")
        await asyncio.sleep(delay)
        
        if len(all_leads) >= 1000:
            break

    # Display summary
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